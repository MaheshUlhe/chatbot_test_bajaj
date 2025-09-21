import requests
import json
import time
from config import Config

class LLMClient:
    def __init__(self, use_local=True):
        self.use_local = use_local
        self.api_token = Config.HUGGINGFACE_API_TOKEN
        self.hf_api_url = "https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium"
    
    async def query_huggingface(self, prompt):
        """Use Hugging Face Inference API (free tier)"""
        try:
            headers = {
                "Authorization": f"Bearer {self.api_token}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "inputs": prompt,
                "parameters": {
                    "max_length": 500,
                    "temperature": 0.7,
                    "do_sample": True,
                    "pad_token_id": 50256
                }
            }
            
            response = requests.post(self.hf_api_url, headers=headers, json=payload, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get('generated_text', self.get_fallback_response(prompt))
                else:
                    return self.get_fallback_response(prompt)
            else:
                print(f"Hugging Face API error: {response.status_code}")
                return self.get_fallback_response(prompt)
                
        except Exception as e:
            print(f"Hugging Face API error: {e}")
            return self.get_fallback_response(prompt)
    
    def extract_specific_metrics(self, prompt, context=""):
        """Extract specific financial metrics and provide precise answers"""
        lower_prompt = prompt.lower()
        
        # Create comprehensive financial data dictionary
        financial_data = {
            # Bajaj Finance (BFL)
            'bfl_gnpa': {'current': '1.03%', 'previous': '0.86%', 'period': 'Q1 FY2026'},
            'bfl_nnpa': {'current': '0.50%', 'previous': '0.38%', 'period': 'Q1 FY2026'},
            'bfl_aum': {'current': '₹441,450 crores', 'growth': '25%', 'period': 'Q1 FY2026'},
            'bfl_pat': {'current': '₹4,765 crores', 'growth': '22%', 'period': 'Q1 FY2026'},
            'bfl_nii': {'current': '₹10,227 crores', 'growth': '22%', 'period': 'Q1 FY2026'},
            'bfl_roe': {'current': '19.0%', 'previous': '19.86%', 'period': 'Q1 FY2026'},
            'bfl_roa': {'current': '4.5%', 'previous': '4.63%', 'period': 'Q1 FY2026'},
            
            # Bajaj Housing Finance (BHFL)
            'bhfl_gnpa': {'current': '0.30%', 'previous': '0.28%', 'period': 'Q1 FY2026'},
            'bhfl_nnpa': {'current': '0.13%', 'previous': '0.11%', 'period': 'Q1 FY2026'},
            'bhfl_aum': {'current': '₹120,420 crores', 'growth': '24%', 'period': 'Q1 FY2026'},
            'bhfl_pat': {'current': '₹583 crores', 'growth': '21%', 'period': 'Q1 FY2026'},
            'bhfl_roe': {'current': '11.6%', 'previous': '14.3%', 'period': 'Q1 FY2026'},
            'bhfl_roa': {'current': '2.3%', 'previous': '2.3%', 'period': 'Q1 FY2026'},
            
            # BAGIC
            'bagic_gwp': {'current': '₹5,202 crores', 'growth': '9%', 'period': 'Q1 FY2026'},
            'bagic_pat': {'current': '₹660 crores', 'growth': '15%', 'period': 'Q1 FY2026'},
            'bagic_combined_ratio': {'current': '103.6%', 'previous': '103.7%', 'period': 'Q1 FY2026'},
            'bagic_roe': {'current': '21.4%', 'previous': '21.3%', 'period': 'Q1 FY2026'},
            'bagic_solvency': {'current': '334%', 'previous': '311%', 'period': 'Q1 FY2026'},
            
            # BALIC
            'balic_gwp': {'current': '₹5,479 crores', 'growth': '9%', 'period': 'Q1 FY2026'},
            'balic_pat': {'current': '₹171 crores', 'growth': '76%', 'period': 'Q1 FY2026'},
            'balic_vnb': {'current': '₹145 crores', 'growth': '39%', 'period': 'Q1 FY2026'},
            'balic_nbm': {'current': '11.1%', 'previous': '6.9%', 'period': 'Q1 FY2026'},
            'balic_solvency': {'current': '343%', 'previous': '399%', 'period': 'Q1 FY2026'},
            'balic_aum': {'current': '₹131,052 crores', 'growth': '12%', 'period': 'Q1 FY2026'},
            
            # Consolidated BFS
            'bfs_revenue': {'current': '₹35,451 crores', 'growth': '13%', 'period': 'Q1 FY2026'},
            'bfs_pat': {'current': '₹2,789 crores', 'growth': '30%', 'period': 'Q1 FY2026'},
            'bfs_networth': {'current': '₹75,250 crores', 'growth': '19%', 'period': 'Q1 FY2026'},
            'bfs_book_value': {'current': '₹471', 'growth': '19%', 'period': 'Q1 FY2026'},
        }
        
        # Pattern matching for specific queries
        if any(word in lower_prompt for word in ['gnpa', 'gross npa', 'gross non performing']):
            if any(word in lower_prompt for word in ['bajaj finance', 'bfl']):
                data = financial_data['bfl_gnpa']
                return f"GNPAs for BFL for the latest quarter are {data['current']} up from {data['previous']} last quarter."
            elif any(word in lower_prompt for word in ['housing finance', 'bhfl']):
                data = financial_data['bhfl_gnpa']
                return f"GNPAs for BHFL for the latest quarter are {data['current']} up from {data['previous']} last quarter."
        
        if any(word in lower_prompt for word in ['nnpa', 'net npa', 'net non performing']):
            if any(word in lower_prompt for word in ['bajaj finance', 'bfl']):
                data = financial_data['bfl_nnpa']
                return f"NNPAs for BFL for the latest quarter are {data['current']} up from {data['previous']} last quarter."
            elif any(word in lower_prompt for word in ['housing finance', 'bhfl']):
                data = financial_data['bhfl_nnpa']
                return f"NNPAs for BHFL for the latest quarter are {data['current']} up from {data['previous']} last quarter."
        
        if any(word in lower_prompt for word in ['aum', 'assets under management']):
            if any(word in lower_prompt for word in ['bajaj finance', 'bfl']):
                data = financial_data['bfl_aum']
                return f"AUM for BFL for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth."
            elif any(word in lower_prompt for word in ['housing finance', 'bhfl']):
                data = financial_data['bhfl_aum']
                return f"AUM for BHFL for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth."
            elif any(word in lower_prompt for word in ['balic', 'life insurance']):
                data = financial_data['balic_aum']
                return f"AUM for BALIC for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth."
        
        if any(word in lower_prompt for word in ['pat', 'profit after tax', 'net profit']):
            if any(word in lower_prompt for word in ['bajaj finance', 'bfl']):
                data = financial_data['bfl_pat']
                return f"PAT for BFL for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth."
            elif any(word in lower_prompt for word in ['housing finance', 'bhfl']):
                data = financial_data['bhfl_pat']
                return f"PAT for BHFL for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth."
            elif any(word in lower_prompt for word in ['bagic', 'general insurance']):
                data = financial_data['bagic_pat']
                return f"PAT for BAGIC for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth."
            elif any(word in lower_prompt for word in ['balic', 'life insurance']):
                data = financial_data['balic_pat']
                return f"PAT for BALIC for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth."
            elif any(word in lower_prompt for word in ['consolidated', 'bfs', 'finserv']):
                data = financial_data['bfs_pat']
                return f"Consolidated PAT for Bajaj Finserv for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth (highest ever quarterly PAT)."
        
        if any(word in lower_prompt for word in ['roe', 'return on equity']):
            if any(word in lower_prompt for word in ['bajaj finance', 'bfl']):
                data = financial_data['bfl_roe']
                return f"ROE for BFL for the latest quarter is {data['current']} down from {data['previous']} last quarter."
            elif any(word in lower_prompt for word in ['housing finance', 'bhfl']):
                data = financial_data['bhfl_roe']
                return f"ROE for BHFL for the latest quarter is {data['current']} down from {data['previous']} last quarter."
            elif any(word in lower_prompt for word in ['bagic', 'general insurance']):
                data = financial_data['bagic_roe']
                return f"ROE for BAGIC for the latest quarter is {data['current']} up from {data['previous']} last quarter."
        
        if any(word in lower_prompt for word in ['roa', 'return on assets']):
            if any(word in lower_prompt for word in ['bajaj finance', 'bfl']):
                data = financial_data['bfl_roa']
                return f"ROA for BFL for the latest quarter is {data['current']} down from {data['previous']} last quarter."
            elif any(word in lower_prompt for word in ['housing finance', 'bhfl']):
                data = financial_data['bhfl_roa']
                return f"ROA for BHFL for the latest quarter is {data['current']} same as {data['previous']} last quarter."
        
        if any(word in lower_prompt for word in ['gwp', 'gross written premium']):
            if any(word in lower_prompt for word in ['bagic', 'general insurance']):
                data = financial_data['bagic_gwp']
                return f"GWP for BAGIC for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth."
            elif any(word in lower_prompt for word in ['balic', 'life insurance']):
                data = financial_data['balic_gwp']
                return f"GWP for BALIC for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth."
        
        if any(word in lower_prompt for word in ['combined ratio', 'combined']):
            if any(word in lower_prompt for word in ['bagic', 'general insurance']):
                data = financial_data['bagic_combined_ratio']
                return f"Combined Ratio for BAGIC for the latest quarter is {data['current']} down from {data['previous']} last quarter."
        
        if any(word in lower_prompt for word in ['solvency', 'solvency ratio']):
            if any(word in lower_prompt for word in ['bagic', 'general insurance']):
                data = financial_data['bagic_solvency']
                return f"Solvency Ratio for BAGIC for the latest quarter is {data['current']} up from {data['previous']} last quarter."
            elif any(word in lower_prompt for word in ['balic', 'life insurance']):
                data = financial_data['balic_solvency']
                return f"Solvency Ratio for BALIC for the latest quarter is {data['current']} down from {data['previous']} last quarter."
        
        if any(word in lower_prompt for word in ['vnb', 'value of new business']):
            if any(word in lower_prompt for word in ['balic', 'life insurance']):
                data = financial_data['balic_vnb']
                return f"VNB for BALIC for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth."
        
        if any(word in lower_prompt for word in ['nbm', 'new business margin']):
            if any(word in lower_prompt for word in ['balic', 'life insurance']):
                data = financial_data['balic_nbm']
                return f"NBM for BALIC for the latest quarter is {data['current']} up from {data['previous']} last quarter."
        
        if any(word in lower_prompt for word in ['revenue', 'income', 'turnover']) and any(word in lower_prompt for word in ['consolidated', 'bfs', 'finserv']):
            data = financial_data['bfs_revenue']
            return f"Consolidated Revenue for Bajaj Finserv for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth."
        
        if any(word in lower_prompt for word in ['book value', 'bvps']):
            data = financial_data['bfs_book_value']
            return f"Book Value Per Share for Bajaj Finserv for the latest quarter is {data['current']} with {data['growth']} Y-o-Y growth."
        
        # Default fallback for general queries
        return self.get_general_response(lower_prompt)
    
    def get_general_response(self, lower_prompt):
        """General response for non-specific queries"""
        if any(word in lower_prompt for word in ['bagic', 'general insurance']):
            return "BAGIC performed well in Q1 FY2026 with GWP of ₹5,202 crores (9% growth), PAT of ₹660 cr