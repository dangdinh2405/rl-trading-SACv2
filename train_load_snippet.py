# Add this code to train.py around line 80-99

# Replace the model creation section with this:

# 3. Create or load SAC model
print("\n3. Creating SAC agent...")

if args.load:
    # Load existing checkpoint for curriculum learning
    print(f"   Loading checkpoint: {args.load}")
    try:
        model = SAC.load(
            args.load,
            env=train_env,
            device=device,
            verbose=1
        )
        print(f"   ✓ Checkpoint loaded successfully")
        print(f"   ✓ Continuing training from previous stage")
    except Exception as e:
        print(f"   ✗ Failed to load: {e}")
        print(f"   Creating new model instead...")
        args.load = None

if not args.load:
    # Create new model
    model = SAC(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=config.SAC_CONFIG['learning_rate'],
        buffer_size=config.SAC_CONFIG['buffer_size'],
        batch_size=config.SAC_CONFIG['batch_size'],
        tau=config.SAC_CONFIG['tau'],
        gamma=config.SAC_CONFIG['gamma'],
        train_freq=config.SAC_CONFIG['train_freq'],
        gradient_steps=config.SAC_CONFIG['gradient_steps'],
        ent_coef=config.SAC_CONFIG['ent_coef'],
        target_entropy=config.SAC_CONFIG['target_entropy'],
        policy_kwargs=config.SAC_CONFIG['policy_kwargs'],
        tensorboard_log=config.LOG_DIR,
        device=device,
        verbose=1
    )
    print(f"   ✓ New SAC agent created")

# Usage for curriculum learning:
# Stage 1: python train.py --total-timesteps 500000
# Stage 2: python train.py --load models/stage1_final.zip --total-timesteps 300000
# Stage 3: python train.py --load models/stage2_final.zip --total-timesteps 500000
# Stage 4: python train.py --load models/stage3_final.zip --total-timesteps 1000000
