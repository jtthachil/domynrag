#!/usr/bin/env python3
"""
Usage Tracker for Azure OpenAI Integration
Automatically tracks token usage across the application
"""

import json
import os
from datetime import datetime
from typing import Optional


class UsageTracker:
    """Simple usage tracker for Azure OpenAI calls"""
    
    def __init__(self, usage_file: str = "azure_openai_usage.json"):
        self.usage_file = usage_file
    
    def track_call(self, 
                   operation: str, 
                   model: str, 
                   prompt_text: str = "", 
                   response_text: str = "",
                   prompt_tokens: Optional[int] = None,
                   completion_tokens: Optional[int] = None):
        """Track an API call with automatic token estimation"""
        
        # Estimate tokens if not provided (rough: 4 chars ≈ 1 token)
        if prompt_tokens is None:
            prompt_tokens = max(1, len(prompt_text) // 4)
        
        if completion_tokens is None:
            completion_tokens = max(1, len(response_text) // 4)
        
        # Load existing data
        if os.path.exists(self.usage_file):
            try:
                with open(self.usage_file, 'r') as f:
                    data = json.load(f)
            except:
                data = {"sessions": [], "total_tokens": 0, "total_requests": 0}
        else:
            data = {"sessions": [], "total_tokens": 0, "total_requests": 0}
        
        # Add new session
        session = {
            "timestamp": datetime.now().isoformat(),
            "operation": operation,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }
        
        data["sessions"].append(session)
        data["total_tokens"] += session["total_tokens"]
        data["total_requests"] += 1
        
        # Save updated data
        try:
            with open(self.usage_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not save usage data: {e}")
        
        return session


# Global tracker instance
_usage_tracker = UsageTracker()

def track_azure_openai_call(operation: str, model: str, prompt: str = "", response: str = ""):
    """Convenience function to track Azure OpenAI usage"""
    try:
        return _usage_tracker.track_call(operation, model, prompt, response)
    except Exception as e:
        # Don't let tracking errors break the main application
        print(f"Warning: Usage tracking failed: {e}")
        return None
