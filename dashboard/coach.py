"""AuraWell Wellness Coach Agent Solution.

This module implements an AI-driven wellness coach using Pydantic AI, providing
structured advice based on user mood scores.
"""

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")



# 1. Define the Schema
class ActionPlan(BaseModel):
    """Structured response schema for the Wellness Coach."""

    mood_summary: str = Field(
        description="A brief summary of the user's current mood state"
    )
    actions: list[str] = Field(
        description="Exactly 3 actionable steps to improve or maintain wellness",
        min_length=3,
        max_length=3,
    )
    recommended_break_duration: int = Field(description="Recommended break in minutes")


# 2. Create the Agent
provider = GoogleProvider(api_key=api_key)

coach_agent = Agent[None, ActionPlan](
    #"google-gla:gemini-3.1-flash-lite-preview",
    model = GoogleModel("gemini-3.1-flash-lite", provider=provider),
    output_type=ActionPlan,
    system_prompt=(
        "You are the AuraWell Wellness Coach. You provide supportive, data-driven "
        "advice based on a user's mood score (0.0 to 1.0). "
        "Keep advice practical and empathetic."
    ),
)


# 3. Logic for the Application
def get_coach_advice(mood_score: float) -> ActionPlan | None:
    """Provides a wellness plan if the mood score indicates intervention.

    Args:
        mood_score: The user's current predicted mood score (0.0 to 1.0).

    Returns:
        A structured ActionPlan if the score is low, otherwise None.
    """
    if mood_score < 0.6:
        
        try:
            prompt = (f"The user has a predicted mood score of {mood_score:.2f}. Generate a wellness plan.")
            result = coach_agent.run_sync(prompt)
            return result.output
        except Exception as e:
            print(f"Error generating wellness advice: {e}")
            
            # Fallback for demo if no API key
            print("LLM call error - manual fallback")
            return ActionPlan(
                mood_summary=f"Mood score of {mood_score} is lower than target.",
                actions=[
                    "Take a 5-minute walk",
                    "Drink a glass of water",
                    "Try a deep breathing exercise",
                ],
                recommended_break_duration=15,
            )
    return None


if __name__ == "__main__":
    # Test local run
    plan = get_coach_advice(0.4)
    if plan:
        print(f"Summary:\n{plan.mood_summary}")
        print(f"Suggestions:\n{plan.actions[0]}\n{plan.actions[1]}\n{plan.actions[2]}")
        print(f"Break: {plan.recommended_break_duration} mins")
