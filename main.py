import numpy as np
from sentence_transformers import SentenceTransformer

def load_model():
    print("Loading embedding model...")
    return SentenceTransformer("all-MiniLM-L6-v2")


def chunk_text(text, chunk_size=100):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

def create_embeddings(model, chunks):
    print("Creating embeddings...")
    return model.encode(chunks)

def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (
        np.linalg.norm(vec1) * np.linalg.norm(vec2)
    )


def search(query, model, chunks, embeddings):
    query_embedding = model.encode([query])[0]
    similarities = []
    for embedding in embeddings:
        sim = cosine_similarity(query_embedding, embedding)
        similarities.append(sim)
    best_match_index = np.argmax(similarities)
    return chunks[best_match_index], similarities[best_match_index]

# ===============================
# 6️⃣ Main Execution
# ===============================
if __name__ == "__main__":
    # Example Document
    document = """
    Machine Learning is a subset of Artificial Intelligence.
    It allows systems to learn from data.
    Deep Learning is a part of Machine Learning based on neural networks.
    Python is widely used in AI development.
    """

    # Load model and embeddings once
    model = load_model()
    all_chunks = chunk_text(document, chunk_size=20)
    embeddings = create_embeddings(model, all_chunks)

    print("\n✅ Ready! Type your query below (or type 'exit' to quit)\n")
    while True:
        query = input("🔍 Enter your query: ").strip()

        if query.lower() == "exit":
            print("Goodbye! 👋")
            break

        if not query:
            print("⚠️  Please enter a valid query.\n")
            continue

        best_chunk, score = search(query, model, all_chunks, embeddings)

        print(f"\n📌 Best Match : {best_chunk}")
        print(f"📊 Similarity Score : {round(float(score), 4)}\n")
