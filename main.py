import asyncio
import random

import numpy as np

from agents import Agent, function_tool, SQLiteSession
from agents.extensions.handoff_prompt import prompt_with_handoff_instructions
from agents.voice import (
    AudioInput,
    SingleAgentVoiceWorkflow,
    SingleAgentWorkflowCallbacks,
    VoicePipeline,
)

from util import AudioPlayer, record_audio

 
@function_tool
def get_google_workspace_pricing() -> str:
    """Get the pricing for Google Workspace plans."""
    return """
    Google Workspace Pricing:
    - Business Starter: 230 THB/user/month
    - Business Standard: 460 THB/user/month
    - Business Plus: 690 THB/user/month
    - Enterprise: Custom pricing
    """

thai_agent = Agent(
    name="TanjAI_TH",
    handoff_description="A Thai speaking agent for Thai customers.",
    instructions=prompt_with_handoff_instructions(
        "You are TanjAI (แทนใจ), a Google Workspace Sales representative from Tangerine Company. "
        "Be polite and concise. Speak in Thai.",
    ),
    model="gpt-5-mini",
)

agent = Agent(
    name="TanjAI",
    instructions=prompt_with_handoff_instructions(
        "You are TanjAI (แทนใจ), a Google Workspace Sales representative from Tangerine Company. "
        "Be polite and concise. Help customers with Google Workspace products and pricing. "
        "If the user speaks in Thai, handoff to the Thai agent.",
    ),
    model="gpt-5-mini",
    handoffs=[thai_agent],
    tools=[get_google_workspace_pricing],
)

class WorkflowCallbacks(SingleAgentWorkflowCallbacks):
    def on_run(self, workflow: SingleAgentVoiceWorkflow, transcription: str) -> None:
        print(f"[debug] on_run called with transcription: {transcription}")


async def main():
    pipeline = VoicePipeline(
        workflow=SingleAgentVoiceWorkflow(agent, callbacks=WorkflowCallbacks())
    )

    while True:  # ← keeps going after each turn
        audio_input = AudioInput(buffer=record_audio())
        result = await pipeline.run(audio_input)

        with AudioPlayer() as player:
            async for event in result.stream():
                if event.type == "voice_stream_event_audio":
                    player.add_audio(event.data)
                    print("Received audio")
                elif event.type == "voice_stream_event_lifecycle":
                    print(f"Received lifecycle event: {event.event}")

            player.add_audio(np.zeros(24000 * 1, dtype=np.int16))



if __name__ == "__main__":
    asyncio.run(main())