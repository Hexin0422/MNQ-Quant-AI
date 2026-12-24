
from copy import deepcopy


class ConversationMemory:

    def __init__(self, max_turns=6):

        self.max_turns = max_turns
        self.history = []

    def add_turn(
        self,
        question,
        answer,
        tool_trace=None
    ):

        self.history.append({
            "question": question,
            "answer": answer,
            "tool_trace": deepcopy(
                tool_trace or []
            )
        })

        if len(self.history) > self.max_turns:

            self.history = self.history[
                -self.max_turns:
            ]

    def get_context(self):

        messages = []

        for turn in self.history:

            messages.append({
                "role": "user",
                "content": turn["question"]
            })

            messages.append({
                "role": "assistant",
                "content": turn["answer"]
            })

        return messages

    def get_last_experiment(self):

        for turn in reversed(self.history):

            if turn["tool_trace"]:

                return deepcopy(
                    turn["tool_trace"]
                )

        return []

    def clear(self):

        self.history = []

    def count(self):

        return len(self.history)


# Independent memory test

if __name__ == "__main__":

    memory = ConversationMemory(
        max_turns=6
    )

    memory.add_turn(
        question="Run a Monte Carlo simulation.",
        answer="Simulation completed.",
        tool_trace=[
            {
                "tool": "run_monte_carlo",
                "arguments": {
                    "strategy": "Expanding_Single",
                    "capital": 35000,
                    "n_simulations": 2000,
                    "recovery": True
                }
            }
        ]
    )

    print("Stored turns:", memory.count())

    print("\nConversation context:")
    print(memory.get_context())

    print("\nLast experiment:")
    print(memory.get_last_experiment())

    memory.clear()

    assert memory.count() == 0

    print("\nMemory reset: PASS")

    print("\nConversation memory test completed.")
