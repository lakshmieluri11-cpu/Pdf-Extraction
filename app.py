import os
from typing import List
from pypdf import PdfReader
from pydantic import BaseModel
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ------------------------
# Define Structured Schema
# ------------------------

class LineItem(BaseModel):
    description: str
    quantity: float
    price: float

class Invoice(BaseModel):
    invoice_number: str
    invoice_date: str
    vendor_name: str
    total_amount: float
    line_items: List[LineItem]

# ------------------------
# Extract Text
# ------------------------

def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    return "\n".join([page.extract_text() for page in reader.pages])

# ------------------------
# LLM Extraction
# ------------------------

def extract_structured_data(pdf_text):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "Extract structured invoice data from the provided document."
            },
            {
                "role": "user",
                "content": pdf_text
            }
        ]
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    text = extract_text("invoice.pdf")
    structured_json = extract_structured_data(text)

    print(structured_json)