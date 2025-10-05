from pypdf import PdfReader
from typing import List
import os

class PDFProcessor:
    """Extract text from PDF files"""
    
    def __init__(self):
        pass
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract all text from a PDF file
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text as a single string
        """
        try:
            reader = PdfReader(pdf_path)
            text = ""
            
            print(f"📄 Processing: {os.path.basename(pdf_path)}")
            print(f"   Total pages: {len(reader.pages)}")
            
            for page_num, page in enumerate(reader.pages, 1):
                page_text = page.extract_text()
                text += page_text + "\n"
                print(f"   ✓ Processed page {page_num}")
            
            print(f"   ✅ Extracted {len(text)} characters\n")
            return text
            
        except Exception as e:
            print(f"   ❌ Error processing PDF: {str(e)}")
            return ""
    
    def extract_text_from_multiple_pdfs(self, pdf_paths: List[str]) -> dict:
        """
        Extract text from multiple PDF files
        
        Args:
            pdf_paths: List of paths to PDF files
            
        Returns:
            Dictionary with filename as key and extracted text as value
        """
        results = {}
        
        print(f"📚 Processing {len(pdf_paths)} PDF file(s)...\n")
        
        for pdf_path in pdf_paths:
            filename = os.path.basename(pdf_path)
            text = self.extract_text_from_pdf(pdf_path)
            if text:
                results[filename] = text
        
        print(f"✅ Successfully processed {len(results)} file(s)")
        return results


# Test function
def test_pdf_processor():
    """Test the PDF processor with a sample file"""
    processor = PDFProcessor()
    
    # You'll need to add a sample PDF to test
    test_pdf = "data/sample.pdf"  # Put a sample PDF here
    
    if os.path.exists(test_pdf):
        text = processor.extract_text_from_pdf(test_pdf)
        print("\n📝 Sample of extracted text:")
        print("-" * 50)
        print(text[:500])  # Print first 500 characters
        print("-" * 50)
    else:
        print("⚠️  No sample PDF found. Add a PDF to 'data/sample.pdf' to test")


if __name__ == "__main__":
    test_pdf_processor()