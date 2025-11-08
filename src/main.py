from src.libs.evaluate import evaluate_policy
from src.libs.space import Environment
from src.libs.train import train_policy_parallel

if __name__ == "__main__":
    env = Environment()
    parallel_policy = train_policy_parallel(env)

    evaluate_policy(env, parallel_policy)
