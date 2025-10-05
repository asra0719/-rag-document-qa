from typing import Dict, List
import os
from dotenv import load_dotenv

load_dotenv()

try:
    from huggingface_hub import InferenceClient
    HUGGINGFACE_AVAILABLE = True
except ImportError:
    HUGGINGFACE_AVAILABLE = False

class QAChain:
    """Question-Answering chain using retrieved context"""
    
    def __init__(self):
        """Initialize QA Chain with Hugging Face"""
        self.api_key = os.getenv("HUGGINGFACE_API_KEY")
        
        if HUGGINGFACE_AVAILABLE and self.api_key:
            try:
                self.client = InferenceClient(token=self.api_key)
                # Use a more reliable model
                self.model_name = "microsoft/Phi-3-mini-4k-instruct"
                print(f"🤖 Using Hugging Face: {self.model_name}")
                print("✅ Model initialized!\n")
                self.use_api = True
            except Exception as e:
                print(f"⚠️  API initialization failed: {e}")
                print("📝 Using fallback mode\n")
                self.use_api = False
        else:
            print("📝 Using fallback mode (no API)\n")
            self.use_api = False
    
    def create_prompt(self, question: str, context_chunks: List[str]) -> str:
        """Create a prompt with context and question"""
        context = "\n\n".join([f"Document {i+1}:\n{chunk}" 
                               for i, chunk in enumerate(context_chunks)])
        
        prompt = f"""Answer the question based on the context below.

Context:
{context}

Question: {question}

Answer:"""
        return prompt
    
    def answer_question(
        self,
        question: str,
        context_chunks: List[str],
        metadata: List[Dict] = None
    ) -> Dict:
        """Generate answer for a question using context"""
        
        sources = []
        if metadata:
            sources = list(set([m.get('source', 'Unknown') for m in metadata]))
        
        if self.use_api:
            try:
                prompt = self.create_prompt(question, context_chunks)
                
                response = self.client.text_generation(
                    prompt,
                    model=self.model_name,
                    max_new_tokens=300,
                    temperature=0.7,
                )
                
                answer = response.strip()
                
                return {
                    "answer": answer,
                    "sources": sources,
                    "context_used": len(context_chunks)
                }
                
            except Exception as e:
                error_msg = str(e)
                if "rate limit" in error_msg.lower():
                    return self._fallback_answer(question, context_chunks, sources, 
                                                "Rate limit reached. Using fallback mode.")
                else:
                    return self._fallback_answer(question, context_chunks, sources, 
                                                f"API error: {error_msg}")
        else:
            return self._fallback_answer(question, context_chunks, sources)
    
    def _fallback_answer(self, question: str, context_chunks: List[str], 
                        sources: List[str], error: str = None) -> Dict:
        """Generate answer without API"""
        if not context_chunks:
            return {
                "answer": "No relevant information found in the documents.",
                "sources": [],
                "context_used": 0
            }
        
        # Simple answer: return the most relevant context
        answer = "Based on the documents:\n\n"
        answer += context_chunks[0][:400]
        if len(context_chunks[0]) > 400:
            answer += "..."
        
        if error:
            answer += f"\n\n(Note: {error})"
        
        return {
            "answer": answer,
            "sources": sources,
            "context_used": len(context_chunks)
        }


def test_qa_chain():
    """Test the QA chain"""
    print("=" * 70)
    print(" " * 20 + "Q&A CHAIN TEST")
    print("=" * 70)
    print()
    
    qa_chain = QAChain()
    
    context_chunks = [
        "Python is a high-level, interpreted programming language created by Guido van Rossum in 1991.",
        "Python is widely used for web development, data science, artificial intelligence, and automation.",
        "The language emphasizes code readability with its notable use of significant indentation."
    ]
    
    metadata = [
        {"source": "python_intro.pdf"},
        {"source": "python_uses.pdf"},
        {"source": "python_intro.pdf"}
    ]
    
    questions = [
        "Who created Python?",
        "What is Python used for?",
        "When was JavaScript created?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*70}")
        print(f"Question {i}: {question}")
        print(f"{'='*70}")
        
        print("🤔 Thinking...")
        result = qa_chain.answer_question(question, context_chunks, metadata)
        
        print(f"\n📝 Answer:")
        print(f"   {result['answer'][:200]}...")
        print(f"\n📚 Sources: {', '.join(result['sources'])}")
        print(f"📊 Context chunks used: {result['context_used']}")
    
    print("\n" + "=" * 70)
    print("✅ Test Complete!")
    print("=" * 70)


if __name__ == "__main__":
    test_qa_chain()