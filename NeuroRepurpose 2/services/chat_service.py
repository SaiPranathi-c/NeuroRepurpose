"""
Chat Service - Extract from clean_nvidia_app.py monolith
"""
import logging
from typing import Dict, List, Any, Optional
from core.config_loader import config
from services.filter_service import alzheimer_filter

logger = logging.getLogger(__name__)

class ChatService:
    """Service for handling AI chat functionality"""
    
    def __init__(self):
        self.model_config = config.load_model_config()
        self.app_config = config.load_app_config()
        
        # Initialize chat client (remove hardcoding)
        self.chat_client = self._initialize_chat_client()
        
    def _initialize_chat_client(self):
        """Initialize chat client based on configuration"""
        try:
            # Try to import and use the existing chat module
            from cipherq_semantic_chat import CipherQSemanticChat
            return CipherQSemanticChat()
        except ImportError as e:
            logger.warning(f"Chat client not available: {e}")
            return None
    
    def process_drug_query(self, query: str) -> Dict[str, Any]:
        """Process drug queries using complete dynamic pipeline"""
        try:
            # Use the dynamic pipeline service for complete processing
            from services.dynamic_pipeline_service import dynamic_pipeline
            
            logger.info(f"Processing query with dynamic pipeline: {query}")
            
            # Run complete pipeline: Real data -> BioCypher -> Quantum -> ML -> DiffDock
            response = dynamic_pipeline.process_complete_drug_query(query)
            
            # Apply Alzheimer's drug filtering if recommendations exist
            if "drug_recommendations" in response:
                original_drugs = response["drug_recommendations"]
                filtered_drugs = self._filter_drug_recommendations(original_drugs)
                response["drug_recommendations"] = filtered_drugs
                
                # Add exclusion info
                excluded_count = len(original_drugs) - len(filtered_drugs)
                if excluded_count > 0:
                    response["exclusion_info"] = {
                        "excluded_ad_drugs": excluded_count,
                        "reason": "Drugs already approved for Alzheimer's disease"
                    }
            
            return response
            
        except Exception as e:
            logger.error(f"Error in dynamic pipeline processing: {e}")
            # Fallback to basic chat if dynamic pipeline fails
            return self._fallback_chat_processing(query)
    
    def _filter_drug_recommendations(self, drug_recommendations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter out existing Alzheimer's drugs from recommendations"""
        if not drug_recommendations:
            return drug_recommendations
        
        filtered_recommendations = []
        
        for drug_rec in drug_recommendations:
            drug_name = drug_rec.get("name", drug_rec.get("drug", ""))
            
            if not alzheimer_filter.is_alzheimer_drug(drug_name):
                filtered_recommendations.append(drug_rec)
            else:
                logger.debug(f"Filtered out existing AD drug: {drug_name}")
        
        return filtered_recommendations
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get chat model information for transparency"""
        model_info = self.model_config.get("models", {}).get("conversational_ai", {})
        return {
            "model_name": model_info.get("name", "Unknown"),
            "model_version": model_info.get("version", "Unknown"),
            "description": model_info.get("description", ""),
            "status": "Online" if self.chat_client else "Offline"
        }
    
    def _fallback_chat_processing(self, query: str) -> Dict[str, Any]:
        """Fallback chat processing if dynamic pipeline fails"""
        if not self.chat_client:
            return {"error": "Chat service not available", "results": []}
        
        try:
            chat_response = self.chat_client.process_semantic_query(query)
            return chat_response
        except Exception as e:
            logger.error(f"Fallback chat processing failed: {e}")
            return {"error": str(e), "results": []}

    def get_chat_suggestions(self) -> List[str]:
        """Get suggested chat queries for dynamic pipeline testing"""
        return [
            "Find ACE inhibitors for neuroprotection",
            "Analyze metformin targeting AMPK pathway", 
            "Which statins show promise for cardiovascular protection?",
            "Show drugs targeting diabetes with anti-inflammatory effects",
            "Find compounds that cross blood-brain barrier for CNS diseases",
            "Dock aspirin to BACE1 protein target",
            "Evaluate pioglitazone for metabolic pathway modulation"
        ]

# Global instance  
chat_service = ChatService()