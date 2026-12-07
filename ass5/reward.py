def reward_function(response, reference_answers):
    response = response.strip().lower()
    
    if not response:
        return -5.0

    reward = 0.0

    # Prefix reward shaping
    if response.startswith("the answer is "):
        reward += 6.0

    elif response.startswith("the answer "):
        reward += 3.0

    elif response.startswith("the "):
        reward += 1.0

    else:
        reward -= 2.0

    # Ending reward
    if response.endswith("."):
        reward += 2.0
    else:
        reward -= 1.0

    # Extract actual answer
    answer = response.removeprefix("the answer is ")
    answer = answer.rstrip(".").strip()

    # Correctness reward
    if any(
        answer == ref.lower().rstrip(".").strip()
        for ref in reference_answers
    ):
        reward += 5.0
    else:
        reward -= 2.0

    return reward