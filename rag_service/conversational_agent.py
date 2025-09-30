#!/usr/bin/env python3
"""
Conversational QA Agent with Memory and Temporal Reasoning
Maintains conversation history and highlights temporal relationships in answers.
"""

from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
import json
import re
import os

from models.llm import generate_qa_response
from .agent import agentic_graph_rag
from .global_agent import global_hybrid_qa, global_qa


@dataclass
class ConversationTurn:
    """Represents a single turn in the conversation"""
    timestamp: str
    question: str
    answer: str
    context: str
    company: Optional[str] = None
    temporal_entities: List[str] = None
    reasoning_chain: List[str] = None

    def __post_init__(self):
        if self.temporal_entities is None:
            self.temporal_entities = []
        if self.reasoning_chain is None:
            self.reasoning_chain = []


class ConversationalQAAgent:
    """
    Enhanced QA Agent with conversation memory and temporal reasoning capabilities
    """
    
    def __init__(self, max_history: int = 10):
        self.conversation_history: List[ConversationTurn] = []
        self.max_history = max_history
        self.temporal_patterns = [
            r'\b(20\d{2})\b',  # Years like 2020, 2021
            r'\b(Q[1-4])\b',   # Quarters like Q1, Q2
            r'\b(fiscal\s+year)\b',  # Fiscal year
            r'\b(year\s+over\s+year)\b',  # YoY
            r'\b(quarter\s+over\s+quarter)\b',  # QoQ
            r'\b(annually?|yearly)\b',  # Annual/yearly
            r'\b(monthly|quarterly)\b',  # Time periods
            r'\b(before|after|during|since|until)\b',  # Temporal prepositions
            r'\b(increased?|decreased?|grew|declined)\b',  # Change indicators
            r'\b(previous|prior|next|following)\b',  # Relative time
        ]
    
    def extract_temporal_entities(self, text: str) -> List[str]:
        """Extract temporal entities and relationships from text"""
        temporal_entities = []
        text_lower = text.lower()
        
        for pattern in self.temporal_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            temporal_entities.extend(matches)
        
        return list(set(temporal_entities))
    
    def build_conversation_context(self, current_question: str) -> str:
        """Build context from conversation history"""
        if not self.conversation_history:
            return ""
        
        context_parts = ["## Conversation History:"]
        
        # Include last 3 turns for context
        recent_history = self.conversation_history[-3:]
        
        for i, turn in enumerate(recent_history, 1):
            context_parts.append(f"**Turn {i}:**")
            context_parts.append(f"Q: {turn.question}")
            context_parts.append(f"A: {turn.answer[:200]}..." if len(turn.answer) > 200 else f"A: {turn.answer}")
            
            if turn.temporal_entities:
                context_parts.append(f"Temporal Context: {', '.join(turn.temporal_entities)}")
            context_parts.append("")
        
        context_parts.append(f"**Current Question:** {current_question}")
        context_parts.append("Please provide a coherent answer that builds on the conversation history.")
        
        return "\n".join(context_parts)
    
    def generate_temporal_reasoning_prompt(self, question: str, context: str, conversation_context: str) -> str:
        """Generate an enhanced prompt that emphasizes temporal reasoning"""
        
        prompt = f"""You are a financial analyst AI with expertise in temporal reasoning and financial knowledge graphs.

{conversation_context}

**Retrieved Context:**
{context}

**Current Question:** {question}

**Instructions:**
1. **Temporal Analysis**: Identify and highlight any temporal relationships, trends, or time-based patterns in your answer
2. **Reasoning Chain**: Show your step-by-step reasoning process
3. **Context Integration**: Build upon previous conversation turns when relevant
4. **Financial Insights**: Provide business context for temporal changes (e.g., why revenue increased, market factors)

**Response Format:**
🕒 **Temporal Context:** [Highlight key time periods, trends, and temporal relationships]

📊 **Answer:** [Your main response with temporal reasoning integrated]

🔗 **Reasoning Chain:**
1. [Step 1 of your reasoning]
2. [Step 2 of your reasoning]
3. [Final conclusion]

⏱️ **Timeline Insights:** [Any temporal patterns or trends worth noting]

Please provide a comprehensive answer that emphasizes temporal relationships and builds on our conversation history."""

        return prompt
    
    def ask_conversational(
        self,
        question: str,
        company_name: Optional[str] = None,
        is_global: bool = False,
        **kwargs
    ) -> Tuple[str, str, Dict[str, Any]]:
        """
        Ask a question with conversation memory and temporal reasoning
        
        Returns: (answer, context, metadata)
        """
        
        # Build conversation context
        conversation_context = self.build_conversation_context(question)
        
        # Get base answer using existing RAG
        if is_global:
            if company_name:
                # Global hybrid
                base_answer, base_context, selected_company = global_hybrid_qa(
                    question, **kwargs
                )
            else:
                # Global vector-only
                base_answer, base_context = global_qa(question, **kwargs)
                selected_company = None
        else:
            # Company-specific
            base_answer, base_context = agentic_graph_rag(
                question, company_name, **kwargs
            )
            selected_company = company_name
        
        # Extract temporal entities
        temporal_entities = self.extract_temporal_entities(question + " " + base_context)
        
        # Generate enhanced prompt with temporal reasoning
        enhanced_prompt = self.generate_temporal_reasoning_prompt(
            question, base_context, conversation_context
        )
        
        try:
            # Get enhanced answer with temporal reasoning
            enhanced_answer = generate_qa_response(enhanced_prompt)
            
            # Extract reasoning chain from answer
            reasoning_chain = self._extract_reasoning_chain(enhanced_answer)
            
        except Exception as e:
            enhanced_answer = f"Enhanced reasoning failed: {e}\n\nBase answer: {base_answer}"
            reasoning_chain = []
        
        # Create conversation turn
        turn = ConversationTurn(
            timestamp=datetime.now().isoformat(),
            question=question,
            answer=enhanced_answer,
            context=base_context,
            company=selected_company,
            temporal_entities=temporal_entities,
            reasoning_chain=reasoning_chain
        )
        
        # Add to history (keep only max_history turns)
        self.conversation_history.append(turn)
        if len(self.conversation_history) > self.max_history:
            self.conversation_history.pop(0)
        
        # Prepare metadata
        metadata = {
            "temporal_entities": temporal_entities,
            "reasoning_chain": reasoning_chain,
            "conversation_turn": len(self.conversation_history),
            "selected_company": selected_company,
            "has_conversation_context": len(self.conversation_history) > 1
        }
        
        return enhanced_answer, base_context, metadata
    
    def _extract_reasoning_chain(self, answer: str) -> List[str]:
        """Extract reasoning chain from the enhanced answer"""
        reasoning_chain = []
        
        # Look for numbered reasoning steps
        reasoning_section = re.search(r'🔗 \*\*Reasoning Chain:\*\*(.*?)(?=⏱️|\Z)', answer, re.DOTALL)
        if reasoning_section:
            reasoning_text = reasoning_section.group(1)
            steps = re.findall(r'\d+\.\s*(.+)', reasoning_text)
            reasoning_chain.extend(steps)
        
        return reasoning_chain
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get a summary of the current conversation"""
        if not self.conversation_history:
            return {"total_turns": 0, "companies_discussed": [], "temporal_entities": []}
        
        companies = list(set(turn.company for turn in self.conversation_history if turn.company))
        all_temporal_entities = []
        for turn in self.conversation_history:
            all_temporal_entities.extend(turn.temporal_entities)
        
        return {
            "total_turns": len(self.conversation_history),
            "companies_discussed": companies,
            "temporal_entities": list(set(all_temporal_entities)),
            "last_question": self.conversation_history[-1].question,
            "conversation_start": self.conversation_history[0].timestamp
        }
    
    def clear_conversation(self):
        """Clear conversation history"""
        self.conversation_history = []
    
    def export_conversation(self, filepath: str):
        """Export conversation to JSON file"""
        conversation_data = {
            "exported_at": datetime.now().isoformat(),
            "total_turns": len(self.conversation_history),
            "conversation": [
                {
                    "timestamp": turn.timestamp,
                    "question": turn.question,
                    "answer": turn.answer,
                    "company": turn.company,
                    "temporal_entities": turn.temporal_entities,
                    "reasoning_chain": turn.reasoning_chain
                }
                for turn in self.conversation_history
            ]
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(conversation_data, f, indent=2, ensure_ascii=False)


# Global conversation agents (one per session)
_company_agents: Dict[str, ConversationalQAAgent] = {}
_global_agent: ConversationalQAAgent = None


def get_company_agent(company_name: str) -> ConversationalQAAgent:
    """Get or create a conversational agent for a specific company"""
    global _company_agents
    
    if company_name not in _company_agents:
        _company_agents[company_name] = ConversationalQAAgent()
    
    return _company_agents[company_name]


def get_global_agent() -> ConversationalQAAgent:
    """Get or create the global conversational agent"""
    global _global_agent
    
    if _global_agent is None:
        _global_agent = ConversationalQAAgent()
    
    return _global_agent


def clear_all_conversations():
    """Clear all conversation histories"""
    global _company_agents, _global_agent
    
    _company_agents = {}
    _global_agent = None
