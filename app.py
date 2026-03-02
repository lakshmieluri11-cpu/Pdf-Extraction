import os
import json
from typing import List
import streamlit as st
from pypdf import PdfReader
from pydantic import BaseModel
from openai import OpenAI

# ------------------------
# OpenAI Client
# ------------------------

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OPENAI_API_KEY not found in environment variables.")
    st.stop()

client = OpenAI(api_key=api_key)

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
# Extract Text from PDF
# ------------------------

def extract_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text

# ------------------------
# LLM Structured Extraction
# ------------------------

def extract_structured_data(pdf_text):

    schema = {
        "type": "object",
        "properties": {
            "invoice_number": {"type": "string"},
            "invoice_date": {"type": "string"},
            "vendor_name": {"type": "string"},
            "total_amount": {"type": "number"},
            "line_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "description": {"type": "string"},
                        "quantity": {"type": "number"},
                        "price": {"type": "number"}
                    },
                    "required": ["description", "quantity", "price"]
                }
            }
        },
        "required": [
            "invoice_number",
            "invoice_date",
            "vendor_name",
            "total_amount",
            "line_items"
        ]
    }

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "invoice_schema",
                "schema": schema
            }
        },
        messages=[
            {
                "role": "system",
                "content": "Extract structured invoice data from the document text."
            },
            {
                "role": "user",
                "content": pdf_text
            }
        ]
    )

    return response.choices[0].message.content

# ------------------------
# Streamlit UI
# ------------------------

st.set_page_config(page_title="Invoice Extractor", layout="wide")
st.title("📄 AI Invoice Extraction")

uploaded_file = st.file_uploader("Upload Invoice PDF", type=["pdf"])

if uploaded_file:
    with st.spinner("Extracting text from PDF..."):
        pdf_text = extract_text(uploaded_file)

    st.success("Text extracted successfully!")

    with st.spinner("Extracting structured invoice data using LLM..."):
        structured_json = extract_structured_data(pdf_text)

    parsed_output = json.loads(structured_json)

    st.subheader("📊 Structured Invoice Data")
    st.json(parsed_output)

    # Optional download
    st.download_button(
        "Download JSON",
        data=json.dumps(parsed_output, indent=2),
        file_name="invoice_extracted.json",
        mime="application/json"
    )
