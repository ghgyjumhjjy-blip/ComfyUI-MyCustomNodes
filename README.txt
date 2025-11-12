Auto Chroma BG Picker V2 (ComfyUI custom node)
====================================================
专为“白底+主体”输入设计：自动从白底分离主体，再做安全底色挑选。

安装：
1) 解压 auto_chroma_bg_v2 到 ComfyUI/custom_nodes/
2) 确认路径：ComfyUI/custom_nodes/auto_chroma_bg_v2/__init__.py
3) 重启 ComfyUI，搜索：Auto Chroma BG Picker V2 (white-bg aware)

新增参数：
- minor_color_threshold：小比例颜色阈值（默认 0.02）。主体中只要某色相段占比≥该值，也会被纳入禁区，避免细节色（如紫色点缀）被忽略。
- assume_white_bg：默认 True；未提供 subject_mask 时，基于白底假设自动生成主体 mask。
- white_s_thresh / white_v_thresh：白底判定阈值，S≤阈值且 V≥阈值判定为背景。

输出：
- R、G、B：建议的纯色底色
- preview：同分辨率纯色预览图
- explain：参数和选色说明字符串
