# import pickle
# import matplotlib.pyplot as plt
# import numpy as np

# # Load Subject 1 data (replace with your actual path)
# pkl_path = "Results/BODY25/footformer/com_contact_pressure/kld_def/seq_9_lr_0.0002_bs_512__adamw__cosine_warmup_pose_dim512_heads_8_layers_4_dropout_0.2_pos_learnable_decoder_dim_128_mlpd_1024_embedder_gcn_multi/eval/output/subject1_output.pkl"

# with open(pkl_path, 'rb') as f:
#     data = pickle.load(f)

# # Extract left foot data
# gt_left = data['targets']['contact'][:, 0]
# pred_left = data['predictions']['contact'][:, 0]

# # Keep only the first 6000 frames (exactly 2 minutes at 50Hz)
# frames_to_plot = 6000
# gt_segment = gt_left[:frames_to_plot]
# pred_segment = pred_left[:frames_to_plot]

# # Create time axis (in seconds)
# time_axis = np.arange(frames_to_plot) / 50.0

# plt.figure(figsize=(20, 5)) # Elongate the canvas slightly to avoid visual clutter over the 2-minute span
# plt.plot(time_axis, gt_segment, label="Ground Truth (Real)", color="blue", linewidth=2)
# # Overlay the prediction using a dashed style for easy comparison
# plt.plot(time_axis, pred_segment, label="Model Prediction (50Hz)", color="red", linewidth=2, linestyle='--')

# plt.title("Foot Contact Waveform: Real vs Prediction (First 2 Minutes)")
# plt.xlabel("Time (Seconds)")
# plt.ylabel("Contact Probability (1=Contact, 0=Air)")
# plt.yticks([0, 1])
# plt.legend()
# plt.grid(True)

# # Save the plot
# plt.savefig("waveform_comparison.png")
# print("Waveform saved to waveform_comparison.png! Go check the picture!")
import pickle
import matplotlib.pyplot as plt
import numpy as np

# Load Subject 1 data (replace with your actual path)
pkl_path = "Results/BODY25/footformer/com_contact_pressure/kld_def/seq_9_lr_0.0002_bs_512__adamw__cosine_warmup_pose_dim512_heads_8_layers_4_dropout_0.2_pos_learnable_decoder_dim_128_mlpd_1024_embedder_gcn_multi/eval/output/subject1_output.pkl"

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

# Extract left foot data
gt_left = data['targets']['contact'][:, 0]
pred_left = data['predictions']['contact'][:, 0]

# Keep only the first 6000 frames (exactly 2 minutes at 50Hz)
frames_to_plot = 6000
gt_segment = gt_left[:frames_to_plot]
pred_segment = pred_left[:frames_to_plot]

# 【新增核心逻辑】：对模型预测概率进行二值化处理
threshold = 0.5
pred_binarized = (pred_segment >= threshold).astype(int)

# Create time axis (in seconds)
time_axis = np.arange(frames_to_plot) / 50.0

# 创建上下两张图的画布
fig, axes = plt.subplots(2, 1, figsize=(20, 10), sharex=True)

# ===== 第一张图：真实 vs 原始概率（你原版的效果） =====
axes[0].plot(time_axis, gt_segment, label="Ground Truth (Real)", color="blue", linewidth=2)
axes[0].plot(time_axis, pred_segment, label="Raw Model Prediction (Probs)", color="red", linewidth=2, linestyle='--')
axes[0].set_title("Foot Contact Waveform: Real vs Raw Prediction (Probabilities)")
axes[0].set_ylabel("Probability")
axes[0].set_yticks([0, 0.5, 1])
axes[0].legend(loc="upper right")
axes[0].grid(True)

# ===== 第二张图：真实 vs 二值化预测（你要的新版本） =====
# 小技巧：把GT画粗一点且半透明，预测画成虚线，这样重合的时候两个颜色都能看见
axes[1].plot(time_axis, gt_segment, label="Ground Truth (Real)", color="blue", linewidth=5, alpha=0.4)
axes[1].plot(time_axis, pred_binarized, label="Binarized Prediction (Threshold=0.5)", color="green", linewidth=2, linestyle='--')
axes[1].set_title("Foot Contact Waveform: Real vs Binarized Prediction")
axes[1].set_xlabel("Time (Seconds)")
axes[1].set_ylabel("Binary Contact State")
axes[1].set_yticks([0, 1])
axes[1].legend(loc="upper right")
axes[1].grid(True)

plt.tight_layout()

# Save the plot
plt.savefig("waveform_comparison_binarized.png", dpi=150)
print("Waveform saved to waveform_comparison_binarized.png! Go check the picture!")