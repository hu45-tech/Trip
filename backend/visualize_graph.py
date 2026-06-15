"""Print the trip planner LangGraph as Mermaid."""


def visualize_graph():
    mermaid_code = """```mermaid
graph TD
    Start([Start]) --> M[Memory Curator]
    M --> O[Travel Orchestrator]
    O --> I[Info Scout]
    I --> O
    O --> R[Route Strategist]
    R --> O
    O --> S[Hybrid Scheduler]
    S --> Q[Quality Critic]
    Q --> End([End])
```"""
    print(mermaid_code)


if __name__ == "__main__":
    visualize_graph()