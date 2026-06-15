"""Print a compact view of the LangGraph workflow."""

from app.graph.trip_planner import LangGraphTripPlanner


def visualize_workflow():
    try:
        planner = LangGraphTripPlanner()
        print("\n" + "=" * 60)
        print("LangGraph workflow")
        print("=" * 60)
        print("START -> memory_curator -> travel_orchestrator")
        print("travel_orchestrator -> info_scout_agent -> travel_orchestrator")
        print("travel_orchestrator -> route_strategist_agent -> travel_orchestrator")
        print("travel_orchestrator -> hybrid_scheduler_agent -> quality_critic_agent -> END")

        try:
            img = planner.app.get_graph().draw_mermaid_png()
            with open("langgraph_workflow.png", "wb") as f:
                f.write(img)
            print("Saved langgraph_workflow.png")
        except Exception as exc:
            print(f"Could not render graph image: {exc}")

        mermaid_code = """graph TB
    START([Start]) --> M[Memory Curator]
    M --> O[Travel Orchestrator]
    O --> I[Info Scout]
    I --> O
    O --> R[Route Strategist]
    R --> O
    O --> S[Hybrid Scheduler]
    S --> Q[Quality Critic]
    Q --> END([End])
"""
        print("\nMermaid:")
        print(mermaid_code)
        with open("langgraph_workflow.mmd", "w", encoding="utf-8") as f:
            f.write(mermaid_code)
        print("Saved langgraph_workflow.mmd")
    except Exception as exc:
        print(f"Visualization failed: {exc}")


if __name__ == "__main__":
    visualize_workflow()