#!/usr/bin/env python3
"""
Azure OpenAI Usage Monitor
Monitor your Azure OpenAI API usage, costs, and remaining credits
"""

import os
import sys
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Any
import requests

# Add parent directory to path to find config module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from config.settings import AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY
except ImportError:
    # Fallback: try to get from environment or streamlit secrets
    try:
        import streamlit as st
        AZURE_OPENAI_ENDPOINT = st.secrets.get("AZURE_OPENAI_ENDPOINT")
        AZURE_OPENAI_API_KEY = st.secrets.get("AZURE_OPENAI_API_KEY")
    except:
        AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
        AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")

# Azure Management API endpoints
AZURE_MANAGEMENT_API = "https://management.azure.com"


class AzureOpenAIUsageMonitor:
    """Monitor Azure OpenAI usage and costs"""
    
    def __init__(self):
        self.endpoint = AZURE_OPENAI_ENDPOINT
        self.api_key = AZURE_OPENAI_API_KEY
        
        if not self.endpoint or not self.api_key:
            raise ValueError("Azure OpenAI endpoint and API key must be configured")
        
        # Extract resource info from endpoint
        self.resource_name = self.endpoint.replace("https://", "").replace(".openai.azure.com/", "")
        
    def test_api_connection(self) -> Dict[str, Any]:
        """Test the API connection and get basic info"""
        try:
            # Test with a simple API call
            try:
                from models.llm import azure_client
            except ImportError:
                azure_client = None
            
            if azure_client:
                # Try to list models to test connection
                url = f"{self.endpoint}openai/models"
                headers = {
                    "api-key": self.api_key,
                    "Content-Type": "application/json"
                }
                
                response = requests.get(url, headers=headers, params={"api-version": "2024-02-01"})
                
                if response.status_code == 200:
                    models = response.json()
                    return {
                        "status": "connected",
                        "resource_name": self.resource_name,
                        "endpoint": self.endpoint,
                        "available_models": len(models.get("data", [])),
                        "models": [model.get("id") for model in models.get("data", [])]
                    }
                else:
                    return {
                        "status": "error",
                        "message": f"API call failed: {response.status_code}",
                        "response": response.text
                    }
            else:
                return {
                    "status": "error", 
                    "message": "Azure OpenAI client not initialized"
                }
                
        except Exception as e:
            return {
                "status": "error",
                "message": str(e)
            }
    
    def estimate_token_usage(self, text: str) -> int:
        """Rough estimation of token count (4 chars ≈ 1 token for English)"""
        return max(1, len(text) // 4)
    
    def track_local_usage(self, operation: str, model: str, prompt_tokens: int = 0, completion_tokens: int = 0):
        """Track usage locally in a JSON file"""
        usage_file = "azure_openai_usage.json"
        
        # Load existing usage
        if os.path.exists(usage_file):
            try:
                with open(usage_file, 'r') as f:
                    usage_data = json.load(f)
            except:
                usage_data = {"sessions": [], "total_tokens": 0, "total_requests": 0}
        else:
            usage_data = {"sessions": [], "total_tokens": 0, "total_requests": 0}
        
        # Add new usage
        session_entry = {
            "timestamp": datetime.now().isoformat(),
            "operation": operation,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }
        
        usage_data["sessions"].append(session_entry)
        usage_data["total_tokens"] += session_entry["total_tokens"]
        usage_data["total_requests"] += 1
        
        # Save updated usage
        with open(usage_file, 'w') as f:
            json.dump(usage_data, f, indent=2)
        
        return session_entry
    
    def get_local_usage_summary(self) -> Dict[str, Any]:
        """Get summary of locally tracked usage"""
        usage_file = "azure_openai_usage.json"
        
        if not os.path.exists(usage_file):
            return {
                "status": "no_data",
                "message": "No local usage data found. Start using the system to track usage."
            }
        
        try:
            with open(usage_file, 'r') as f:
                usage_data = json.load(f)
            
            sessions = usage_data.get("sessions", [])
            if not sessions:
                return {"status": "no_sessions", "message": "No usage sessions recorded"}
            
            # Calculate summary statistics
            total_tokens = usage_data.get("total_tokens", 0)
            total_requests = usage_data.get("total_requests", 0)
            
            # Group by model
            model_usage = {}
            for session in sessions:
                model = session.get("model", "unknown")
                if model not in model_usage:
                    model_usage[model] = {"requests": 0, "tokens": 0}
                model_usage[model]["requests"] += 1
                model_usage[model]["tokens"] += session.get("total_tokens", 0)
            
            # Recent usage (last 24 hours)
            recent_cutoff = datetime.now() - timedelta(hours=24)
            recent_sessions = [
                s for s in sessions 
                if datetime.fromisoformat(s["timestamp"]) > recent_cutoff
            ]
            recent_tokens = sum(s.get("total_tokens", 0) for s in recent_sessions)
            
            return {
                "status": "success",
                "summary": {
                    "total_requests": total_requests,
                    "total_tokens": total_tokens,
                    "recent_24h_requests": len(recent_sessions),
                    "recent_24h_tokens": recent_tokens,
                    "model_breakdown": model_usage,
                    "first_session": sessions[0]["timestamp"] if sessions else None,
                    "last_session": sessions[-1]["timestamp"] if sessions else None
                }
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Error reading usage data: {e}"
            }
    
    def estimate_costs(self, usage_summary: Dict[str, Any]) -> Dict[str, Any]:
        """Estimate costs based on Azure OpenAI pricing (as of 2024)"""
        
        # Approximate Azure OpenAI pricing per 1K tokens (USD)
        pricing = {
            "gpt-4o": {"input": 0.0025, "output": 0.01},
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
            "o1": {"input": 0.015, "output": 0.06},
            "text-embedding-3-large": {"input": 0.00013, "output": 0},
            "text-embedding-3-small": {"input": 0.00002, "output": 0}
        }
        
        if usage_summary.get("status") != "success":
            return {"status": "no_data", "message": "No usage data to estimate costs"}
        
        summary = usage_summary["summary"]
        model_breakdown = summary.get("model_breakdown", {})
        
        estimated_costs = {}
        total_estimated_cost = 0
        
        for model, usage in model_breakdown.items():
            tokens = usage["tokens"]
            
            if model in pricing:
                # Assume 75% input tokens, 25% output tokens for estimation
                input_tokens = tokens * 0.75
                output_tokens = tokens * 0.25
                
                input_cost = (input_tokens / 1000) * pricing[model]["input"]
                output_cost = (output_tokens / 1000) * pricing[model]["output"]
                model_cost = input_cost + output_cost
                
                estimated_costs[model] = {
                    "tokens": tokens,
                    "estimated_cost_usd": round(model_cost, 4),
                    "input_cost": round(input_cost, 4),
                    "output_cost": round(output_cost, 4)
                }
                total_estimated_cost += model_cost
            else:
                estimated_costs[model] = {
                    "tokens": tokens,
                    "estimated_cost_usd": "unknown",
                    "note": "Pricing not available for this model"
                }
        
        return {
            "status": "success",
            "estimated_total_cost_usd": round(total_estimated_cost, 4),
            "model_costs": estimated_costs,
            "note": "These are rough estimates based on public pricing. Actual costs may vary.",
            "disclaimer": "Pricing assumes 75% input tokens, 25% output tokens ratio"
        }


def main():
    """Main function to run usage monitoring"""
    print("🔍 Azure OpenAI Usage Monitor")
    print("=" * 50)
    
    try:
        monitor = AzureOpenAIUsageMonitor()
        
        # Test API connection
        print("\n📡 Testing API Connection...")
        connection_info = monitor.test_api_connection()
        
        if connection_info["status"] == "connected":
            print(f"✅ Connected to: {connection_info['resource_name']}")
            print(f"📊 Available models: {connection_info['available_models']}")
            print(f"🎯 models: {', '.join(connection_info['models'][:5])}...")
        else:
            print(f"❌ Connection failed: {connection_info['message']}")
        
        # Get local usage summary
        print("\n📈 Local Usage Summary...")
        usage_summary = monitor.get_local_usage_summary()
        
        if usage_summary["status"] == "success":
            summary = usage_summary["summary"]
            print(f"📊 Total Requests: {summary['total_requests']:,}")
            print(f"🔢 Total Tokens: {summary['total_tokens']:,}")
            print(f"⏰ Recent 24h Requests: {summary['recent_24h_requests']:,}")
            print(f"🔢 Recent 24h Tokens: {summary['recent_24h_tokens']:,}")
            
            print(f"\n📅 Period: {summary['first_session']} to {summary['last_session']}")
            
            print(f"\n🎯 Model Breakdown:")
            for model, usage in summary['model_breakdown'].items():
                print(f"   {model}: {usage['requests']:,} requests, {usage['tokens']:,} tokens")
            
            # Estimate costs
            print(f"\n💰 Cost Estimation...")
            cost_estimate = monitor.estimate_costs(usage_summary)
            
            if cost_estimate["status"] == "success":
                print(f"💵 Estimated Total Cost: ${cost_estimate['estimated_total_cost_usd']:.4f} USD")
                print(f"\n📋 Model Cost Breakdown:")
                for model, costs in cost_estimate['model_costs'].items():
                    if isinstance(costs['estimated_cost_usd'], (int, float)):
                        print(f"   {model}: ${costs['estimated_cost_usd']:.4f} USD ({costs['tokens']:,} tokens)")
                    else:
                        print(f"   {model}: {costs['estimated_cost_usd']} ({costs['tokens']:,} tokens)")
                
                print(f"\n⚠️  {cost_estimate['note']}")
                print(f"⚠️  {cost_estimate['disclaimer']}")
        else:
            print(f"ℹ️  {usage_summary['message']}")
        
        print(f"\n🔧 Monitoring Tips:")
        print(f"   - Usage is tracked locally in 'azure_openai_usage.json'")
        print(f"   - For official usage/billing, check Azure Portal")
        print(f"   - Run this script periodically to monitor usage")
        print(f"   - Grant credits and billing details are in Azure Console")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print(f"\n🔧 Troubleshooting:")
        print(f"   - Check that Azure OpenAI credentials are configured")
        print(f"   - Verify your Azure OpenAI resource is active")
        print(f"   - Ensure you have proper permissions")


if __name__ == "__main__":
    main()
