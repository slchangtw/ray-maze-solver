from src.utils.evaluate import evaluate_policy
from src.utils.space import Environment
from src.utils.train import train_policy_parallel

if __name__ == "__main__":
    env = Environment(n_row=6, n_column=5)
    parallel_policy = train_policy_parallel(env)

    evaluate_policy(env, parallel_policy)
