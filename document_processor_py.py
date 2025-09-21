import re
import math
from collections import Counter, defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class DocumentProcessor:
    def __init__(self):
        self.chunks = []
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        self.tfidf_matrix = None
    
    def chunk_document(self, text, max_chunk_size=1000, overlap=200):
        """Split documents into chunks for better retrieval"""
        # Clean and split text
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        current_chunk = ''
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) > max_chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                
                # Add overlap
                words = current_chunk.split()
                overlap_words = words[-int(overlap/5):] if len(words) > overlap//5 else []
                current_chunk = ' '.join(overlap_words) + ' ' + sentence
            else:
                current_chunk += sentence + '. '
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def calculate_similarity_tfidf(self, query, texts):
        """Calculate similarity using TF-IDF and cosine similarity"""
        try:
            # Combine query with texts for vectorization
            all_texts = [query] + texts
            
            # Fit TF-IDF vectorizer
            tfidf_matrix = self.vectorizer.fit_transform(all_texts)
            
            # Calculate cosine similarity between query (index 0) and all texts
            query_vector = tfidf_matrix[0:1]
            text_vectors = tfidf_matrix[1:]
            
            similarities = cosine_similarity(query_vector, text_vectors).flatten()
            return similarities
        except Exception as e:
            print(f"TF-IDF similarity error: {e}")
            return self.calculate_simple_similarity(query, texts)
    
    def calculate_simple_similarity(self, query, texts):
        """Fallback similarity calculation using word overlap"""
        query_words = set(query.lower().split())
        similarities = []
        
        for text in texts:
            text_words = set(text.lower().split())
            intersection = query_words.intersection(text_words)
            union = query_words.union(text_words)
            
            if len(union) == 0:
                similarity = 0
            else:
                similarity = len(intersection) / len(union)
            
            similarities.append(similarity)
        
        return np.array(similarities)
    
    def find_relevant_chunks(self, query, all_chunks, top_k=3):
        """Find the most relevant chunks for a query"""
        if not all_chunks:
            return []
        
        try:
            similarities = self.calculate_similarity_tfidf(query, all_chunks)
        except:
            similarities = self.calculate_simple_similarity(query, all_chunks)
        
        # Get top K indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Return top chunks with scores
        relevant_chunks = []
        for idx in top_indices:
            if similarities[idx] > 0:  # Only include chunks with positive similarity
                relevant_chunks.append(all_chunks[idx])
        
        return relevant_chunks
    
    def process_documents(self, documents):
        """Process documents and prepare for retrieval"""
        all_chunks = []
        
        for doc in documents.values():
            chunks = self.chunk_document(doc['content'])
            all_chunks.extend(chunks)
        
        self.chunks = all_chunks
        return all_chunks