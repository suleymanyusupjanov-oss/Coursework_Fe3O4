import sys
sys.path.insert(0, 'CODE')
import module_3_raman_1DCNN as m

cfg = m.TrainingConfig(
    n_synthetic_per_class=500,
    n_real_augmentations=50,
    cnn_epochs=30,
    sa_iterations=0,
    save_artifacts=True,
)
m.main(cfg)
