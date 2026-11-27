
from pdf_processor import extract_text


def chunk_text(text, chunk_size=800, overlap=150):

    if not text or not text.strip():
        raise ValueError("No text available for chunking.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":

    pdf_text = extract_text("data/sample.pdf")

    chunks = chunk_text(pdf_text)

    print("Text Chunking Successful!")
    print("-------------------------")

    print("Total chunks:", len(chunks))

    for index, chunk in enumerate(chunks):

        print(f"\nChunk {index + 1}:")
        print(chunk)
