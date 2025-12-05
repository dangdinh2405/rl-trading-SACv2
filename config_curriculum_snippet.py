# Curriculum Learning Configuration
# Add this to the top of config.py or create as config_curriculum.py

# ===== CURRICULUM LEARNING STAGES =====
# Stage 1: Pure alpha (no fees, instant settlement, simple reward)
# Stage 2: Add fees + turnover penalty  
# Stage 3: Add T+2 settlement
# Stage 4: Full system (triple barrier + regime)

CURRICULUM_STAGE = 1  # SET THIS: 1, 2, 3, or 4

# Stage-specific settings
if CURRICULUM_STAGE == 1:
    T_PLUS = 0
    TRANSACTION_COST = 0.0
    USE_TURNOVER_PENALTY = False
    USE_TRIPLE_BARRIER = False
    USE_REGIME_AWARE = False
elif CURRICULUM_STAGE == 2:
    T_PLUS = 0
    TRANSACTION_COST = 0.0005
    USE_TURNOVER_PENALTY = True
    USE_TRIPLE_BARRIER = False
    USE_REGIME_AWARE = False
elif CURRICULUM_STAGE == 3:
    T_PLUS = 2
    TRANSACTION_COST = 0.0005
    USE_TURNOVER_PENALTY = True
    USE_TRIPLE_BARRIER = False
    USE_REGIME_AWARE = False
else:  # Stage 4
    T_PLUS = 2
    TRANSACTION_COST = 0.0005
    USE_TURNOVER_PENALTY = True
    USE_TRIPLE_BARRIER = True
    USE_REGIME_AWARE = True

# Training targets per stage
STAGE_SUCCESS_CRITERIA = {
    1: {'ep_rew_mean': 0.5, 'steps': 500_000},
    2: {'ep_rew_mean': 0.3, 'steps': 300_000},
    3: {'ep_rew_mean': 0.2, 'steps': 500_000},
    4: {'ep_rew_mean': 0.5, 'steps': 1_000_000},
}
