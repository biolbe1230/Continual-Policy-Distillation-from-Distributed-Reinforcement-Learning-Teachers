import metaworld
import numpy as np
from metaworld.policies import ENV_POLICY_MAP

def evaluate_policy(env_name, env_cls, tasks, num_episodes=10):
    """
    Simpler evaluation function for a single policy/environment
    """
    if env_name not in ENV_POLICY_MAP:
        print(f"Skipping {env_name}: No policy found.")
        return 0.0

    env = env_cls()
    policy = ENV_POLICY_MAP[env_name]()
    
    success_count = 0
    
    for i in range(num_episodes):
        # Pick a task (simulating iterate_goal_position)
        task = tasks[i % len(tasks)]
        env.set_task(task)
        
        obs, info = env.reset()
        done = False
        steps = 0
        limit = 500  # Episode horizon
        
        while steps < limit:
            # Get action from scripted policy
            action = policy.get_action(obs)
            
            # Step environment
            obs, reward, done, truncated, info = env.step(action)
            steps += 1
            
            # Check success
            if info.get('success', 0.0) == 1.0:
                success_count += 1
                break # Stop if success (as per user's break)
        
    return success_count / num_episodes

if __name__ == "__main__":
    print("Loading MT50...")
    mt50 = metaworld.MT50()
    
    # Combine train and test classes/tasks for full coverage if needed, 
    # or just use train_classes as representative.
    # MT50 tasks are usually split, but for policy testing we can look at all envs.
    all_envs = {}
    all_envs.update(mt50.train_classes)
    all_envs.update(mt50.test_classes)
    
    all_tasks = mt50.train_tasks + mt50.test_tasks
    
    scores = []
    print(f"\n{'Environment':<30} | {'Score':<10}")
    print("-" * 45)
    
    for env_name, env_cls in all_envs.items():
        # Filter tasks for this specific environment
        my_tasks = [t for t in all_tasks if t.env_name == env_name]
        
        if not my_tasks:
            continue
            
        score = evaluate_policy(env_name, env_cls, my_tasks, num_episodes=50) # Using 50 as in user example
        scores.append(score)
        
        print(f"{env_name:<30} | {score:.2f}")

    print("-" * 45)
    print(f"Average MT50 Success Rate: {np.mean(scores):.2f}")
