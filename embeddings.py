
from text_chunker import chunk_text


def generate_embeddings(pages, model):

    chunks = []
    page_numbers = []

    # Process each PDF page separately
    for page in pages:

        page_chunks = chunk_text(page["text"])

        chunks.extend(page_chunks)

        # Store the page number for every chunk
        page_numbers.extend(
            [page["page"]] * len(page_chunks)
        )

    # Generate embeddings
    embeddings = model.encode(chunks)

    return chunks, embeddings, page_numbers


if __name__ == "__main__":

    from sentence_transformers import SentenceTransformer
    from pdf_processor import extract_pages

    model = SentenceTransformer("all-MiniLM-L6-v2")

    pages = extract_pages("data/sample.pdf")

    chunks, embeddings, page_numbers = generate_embeddings(
        pages,
        model
    )

    print("Embedding Generation Successful!")
    print("----------------------------------")

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    print("\nFirst chunk:")
    print(chunks[0])

    print("\nFirst chunk page number:")
    print(page_numbers[0])
