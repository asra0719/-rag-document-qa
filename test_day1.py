"""
Day 1 Test Script
Tests PDF processing functionality
"""

from utils.pdf_processor import PDFProcessor
import os

def main():
    print("=" * 60)
    print("DAY 1 TEST: PDF Processing")
    print("=" * 60)
    print()
    
    # Initialize processor
    processor = PDFProcessor()
    
    # Check if data directory exists
    if not os.path.exists("data"):
        os.makedirs("data")
        print("✓ Created 'data' directory")
    
    # Look for PDF files in data directory
    pdf_files = [f for f in os.listdir("data") if f.endswith('.pdf')]
    
    if not pdf_files:
        print("⚠️  No PDF files found in 'data' directory")
        print("\n📋 TO TEST:")
        print("1. Download any PDF file (research paper, book, document)")
        print("2. Place it in the 'data' folder")
        print("3. Run this script again: python test_day1.py")
        return
    
    print(f"Found {len(pdf_files)} PDF file(s):\n")
    for pdf in pdf_files:
        print(f"  • {pdf}")
    print()
    
    # Process all PDFs
    pdf_paths = [os.path.join("data", pdf) for pdf in pdf_files]
    results = processor.extract_text_from_multiple_pdfs(pdf_paths)
    
    # Display results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    for filename, text in results.items():
        print(f"\n📄 {filename}")
        print(f"   Length: {len(text)} characters")
        print(f"   Words: ~{len(text.split())} words")
        print(f"\n   First 300 characters:")
        print(f"   {'-' * 50}")
        print(f"   {text[:300]}...")
        print(f"   {'-' * 50}")
    
    print("\n✅ Day 1 Test Complete!")
    print("Next: Tomorrow we'll convert this text to embeddings")

if __name__ == "__main__":
    main()