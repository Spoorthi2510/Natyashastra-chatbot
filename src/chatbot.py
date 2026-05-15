"""
Natyashastra Q&A Chatbot — powered by Ollama (llama3.1) + FAISS.

Usage:
    python src/chatbot.py
"""

import os
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ── Paths ────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")

# ── 1. Load vector store ─────────────────────────────────────────────
if not os.path.exists(os.path.join(VECTORSTORE_DIR, "index.faiss")):
    print("❌ Vector store not found. Run the ingestion step first:")
    print("   python src/ingest.py")
    raise SystemExit(1)

print("🔍 Loading vector store …")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = FAISS.load_local(
    VECTORSTORE_DIR, embeddings, allow_dangerous_deserialization=True
)

# Build a page-level index: page_number → [Document, ...]
from collections import defaultdict
_all_docs = list(vectorstore.docstore._dict.values())
PAGE_INDEX: dict[int, list] = defaultdict(list)
for doc in _all_docs:
    pg = doc.metadata.get("page")
    if pg is not None:
        PAGE_INDEX[pg].append(doc)

# Sort chunks within each page by their position (preserves reading order)
for pg in PAGE_INDEX:
    PAGE_INDEX[pg].sort(key=lambda d: d.page_content[:80])


def page_aware_retrieve(question: str, initial_k: int = 6, neighbor_threshold: float = 0.45) -> list:
    """
    1. Retrieve initial_k chunks via MMR.
    2. For every matched page, pull ALL chunks from that page (no partial pages).
    3. For adjacent pages (±1), only include them if at least one of their
       chunks has a similarity score above `neighbor_threshold` to the query.
    """
    print("\n" + "="*70)
    print(f" RETRIEVAL DEBUG: '{question[:80]}...'")
    print("="*70)
    
    seed_docs = vectorstore.max_marginal_relevance_search(
        question, k=initial_k, fetch_k=30
    )

    print(f"\n STEP 1: Initial MMR results ({len(seed_docs)} chunks):")
    for i, doc in enumerate(seed_docs, 1):
        pg = doc.metadata.get("page", "?")
        preview = doc.page_content[:120].replace("\n", " ")
        print(f"  {i}. Page {pg + 1}: {preview}...")

    # Pages that were directly hit — always fully included
    matched_pages = {doc.metadata.get("page") for doc in seed_docs if doc.metadata.get("page") is not None}
    print(f"\n STEP 2: Matched pages: {sorted([p + 1 for p in matched_pages])}")

    # Check adjacent pages for relevance before including them
    candidate_neighbors = set()
    for pg in matched_pages:
        candidate_neighbors.update([pg - 1, pg + 1])
    candidate_neighbors -= matched_pages  # don't re-check already matched pages
    
    # Filter out invalid pages (< 0)
    candidate_neighbors = {p for p in candidate_neighbors if p >= 0}
    print(f"\n STEP 3: Checking neighbor pages (±1): {sorted([p + 1 for p in candidate_neighbors]) if candidate_neighbors else 'none'}")

    relevant_neighbors = set()
    if candidate_neighbors:
        # Use similarity_search_with_score to check neighbor relevance
        scored = vectorstore.similarity_search_with_score(question, k=30)
        
        # Track all pages we see in top 30 with their best scores
        page_scores = {}
        for doc, score in scored:
            pg = doc.metadata.get("page")
            if pg is not None:
                if pg not in page_scores or score < page_scores[pg]:
                    page_scores[pg] = score
        
        print(f"\n  All pages in top 30 similarity search (best score per page):")
        for pg in sorted(page_scores.keys()):
            status = ""
            if pg in matched_pages:
                status = "✓ MATCHED"
            elif pg in candidate_neighbors:
                if page_scores[pg] <= neighbor_threshold:
                    status = f"✓ NEIGHBOR (score {page_scores[pg]:.4f} ≤ {neighbor_threshold})"
                else:
                    status = f"✗ NEIGHBOR TOO FAR (score {page_scores[pg]:.4f} > {neighbor_threshold})"
            else:
                status = f"⊗ NOT A NEIGHBOR (not ±1 from matched)"
            print(f"     Page {pg + 1}: {page_scores[pg]:.4f} - {status}")
        
        # Now determine relevant neighbors
        for doc, score in scored:
            pg = doc.metadata.get("page")
            # FAISS L2 distance: lower = more similar; threshold is an L2 cutoff
            if pg in candidate_neighbors and score <= neighbor_threshold:
                relevant_neighbors.add(pg)
    
    if candidate_neighbors and not relevant_neighbors:
        print(f"\n  ✗ No neighbors passed threshold")

    target_pages = matched_pages | relevant_neighbors
    print(f"\n📄 STEP 4: Final target pages: {sorted([p + 1 for p in target_pages])}")

    # Gather all chunks from target pages, in page order
    expanded = []
    seen_contents = set()
    print(f"\n📖 STEP 5: Expanding to full pages:")
    for pg in sorted(target_pages):
        page_chunks = PAGE_INDEX.get(pg, [])
        print(f"  Page {pg + 1}: {len(page_chunks)} chunks")
        for j, doc in enumerate(page_chunks, 1):
            sig = doc.page_content[:120]
            if sig not in seen_contents:
                seen_contents.add(sig)
                expanded.append(doc)
                preview = doc.page_content[:80].replace("\n", " ")
                print(f"    {j}. {preview}...")
    
    print(f"\n✨ Total chunks returned: {len(expanded)}")
    
    # Check for potential issues
    all_pages_in_top30 = set()
    scored_all = vectorstore.similarity_search_with_score(question, k=30)
    for doc, score in scored_all:
        pg = doc.metadata.get("page")
        if pg is not None:
            all_pages_in_top30.add(pg)
    
    missing_relevant = all_pages_in_top30 - target_pages
    if missing_relevant:
        print(f"\n⚠️  WARNING: Pages in top 30 but NOT retrieved: {sorted([p + 1 for p in missing_relevant])}")
        print(f"   Reason: Not in initial top {initial_k} AND not neighbors of matched pages")
        print(f"   💡 Suggestion: Try increasing initial_k or adjusting neighbor_threshold")
    
    print("="*70 + "\n")
    return expanded

# ── 2. Set up LLM & chain ────────────────────────────────────────────
llm = ChatOllama(model="llama3.1", temperature=0.1, num_ctx=32768, num_predict=4096)

SYSTEM_PROMPT = """You are an expert professor of Indian classical arts, specialising in the Natyashastra by Bharata Muni.
You are helping a student prepare for university exams.

IMPORTANT RULES:
1. Answer ONLY from the context provided below. Do NOT use outside knowledge.
2. If the context does not contain enough information, say "I don't have enough information in the provided text to answer this fully" and answer what you can.
3. Always write DETAILED, EXAM-STYLE answers structured as follows:
   • – Define the topic and its significance in Natyashastra like an introduction.
   • – Explain the concept thoroughly with:
     - Types / Classifications (if applicable)
     - Characteristics / Features
     - Examples and illustrations from the text
     - Comparisons with related concepts (if relevant)
   • – Summarise key points and state the importance of the topic like a conclusion.
4. Use bullet points, numbered lists, and sub-headings for clarity.
5. Quote or closely paraphrase the source text where possible.
6. Aim for comprehensive answers (300-500 words minimum).
7. When listing items (e.g. types, bhavas, rasas), ALWAYS list ALL of them with definitions. NEVER truncate or abbreviate the list. If there are 33 items, list all 33. Completeness is critical for exam answers.
8. Be VERY careful to distinguish between different categories. For example: sthayi bhavas, vyabhichari (sanchari) bhavas, and sattvika bhavas are DIFFERENT categories. Do NOT mix items from one category into another. Only include items that the text explicitly assigns to the category being asked about.

Context from the Natyashastra PDF:
─────────────────────────────────
{context}
─────────────────────────────────"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])

chat_history: list = []


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def ask(question: str):
    """Run the RAG chain and return (answer, source_documents)."""
    docs = page_aware_retrieve(question)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({
        "context": format_docs(docs),
        "chat_history": chat_history,
        "question": question,
    })
    # update memory
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=answer))
    return answer, docs

# ── 3. Interactive loop ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  📚 Natyashastra Q&A Chatbot")
    print("  Ask any question about the Natyashastra PDF.")
    print("  Type 'quit' or 'exit' to stop.")
    print("=" * 60)

    while True:
        try:
            question = input("\n🙋 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        answer, sources = ask(question)

        print(f"\n🤖 Bot: {answer}")

        # Optionally show source pages
        if sources:
            pages = sorted({doc.metadata.get("page", "?") for doc in sources})
            page_str = ", ".join(str(p + 1) for p in pages)   # 1-indexed
            print(f"   📖 Sources: page(s) {page_str}")
