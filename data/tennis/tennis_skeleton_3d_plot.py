import plotly.graph_objects as go
import numpy as np

def draw_skeleton_animation(joints_list, edges):
    frames = []
    for idx, joints in enumerate(joints_list):
        traces = []
        # 连线
        for i, j in edges:
            traces.append(go.Scatter3d(
                x=[joints[i][0], joints[j][0]],
                y=[joints[i][1], joints[j][1]],
                z=[joints[i][2], joints[j][2]],
                mode='lines',
                line=dict(color='blue', width=5),
                showlegend=False
            ))
        # 关节点
        traces.append(go.Scatter3d(
            x=joints[:, 0], y=joints[:, 1], z=joints[:, 2],
            mode='markers',
            marker=dict(size=5, color='red'),
            showlegend=False
        ))
        frames.append(go.Frame(data=traces, name=f'frame{idx}'))

    all_joints = np.concatenate(joints_list, axis=0)  # shape: [T * V, 3]
    x_min, x_max = all_joints[:, 0].min(), all_joints[:, 0].max()
    y_min, y_max = all_joints[:, 1].min(), all_joints[:, 1].max()
    z_min, z_max = all_joints[:, 2].min(), all_joints[:, 2].max()

    scene_config = dict(
        xaxis=dict(title='X', range=[x_min, x_max]),
        yaxis=dict(title='Y', range=[y_min, y_max]),
        zaxis=dict(title='Z', range=[z_min, z_max]),
        aspectmode='data',
        camera=dict(eye=dict(x=1.25, y=1.25, z=1.25))
    )
    # 初始帧（取第一帧的 traces 作为起始图形）
    initial_traces = frames[0].data

    fig = go.Figure(
        data=initial_traces,
        layout=go.Layout(
            scene=scene_config,
            title='3D Skeleton Animation',
            updatemenus=[dict(
                type="buttons",
                showactive=False,
                buttons=[
                    dict(label="Play",
                         method="animate",
                         args=[None, {
                             "frame": {"duration": 100, "redraw": True},
                             "fromcurrent": True,
                             "mode": "immediate"
                         }]),
                    dict(label="Pause",
                         method="animate",
                         args=[[None], {
                             "frame": {"duration": 0, "redraw": False},
                             "mode": "immediate"
                         }])
                ]
            )],
            sliders=[{
                "steps": [
                    {"method": "animate", "args": [[f"frame{k}"], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}],
                     "label": f"{k}"}
                    for k in range(len(frames))
                ],
                "transition": {"duration": 0},
                "x": 0, "y": -0.1,
                "currentvalue": {"prefix": "Frame: "}
            }]
        ),
        frames=frames
    )

    fig.show()


# 载入数据
tennis = np.load('tennis.npz', allow_pickle=True)
joints_list = tennis['x_train'][1]
joints_list = joints_list.reshape(-1, 14, 3)  # T, V, C

# 骨架结构
edges = [(1, 2), (1, 9), (1, 12), (3, 4), (3, 6), (4, 5),
         (6, 7), (7, 8), (9, 10), (10, 11), (12, 13), (13, 14)]
adjusted_edges = [(i - 1, j - 1) for i, j in edges]

# 绘图
draw_skeleton_animation(joints_list, adjusted_edges)
