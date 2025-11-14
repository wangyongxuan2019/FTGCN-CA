import cv2
import os
import time

def center_window(window_name, frame_width, frame_height, scale_factor=1.5):
    screen_width = 1920
    screen_height = 1080
    window_width = int(frame_width * scale_factor)
    window_height = int(frame_height * scale_factor)
    window_width = min(window_width, screen_width - 100)
    window_height = min(window_height, screen_height - 100)
    x = (screen_width - window_width) // 2
    y = (screen_height - window_height) // 2
    cv2.moveWindow(window_name, x, y)
    cv2.resizeWindow(window_name, window_width, window_height)

def process_video(video_path):
    if not os.path.exists(video_path):
        print(f"错误：视频文件 '{video_path}' 不存在")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"错误：无法打开视频文件 '{video_path}'")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps

    print(f"视频信息：")
    print(f"  帧率：{fps:.2f} FPS")
    print(f"  总帧数：{total_frames}")
    print(f"  时长：{duration/60:.2f} 分钟")

    # 使用时间戳创建输出目录
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = f"output_frames/{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"创建输出目录：{output_dir}")

    while True:
        frame_input = input(
            f"\n请输入开始位置（帧号 或 时间 mm:ss） 或输入 'q' 退出程序: "
        )

        if frame_input.lower() == 'q':
            print("程序退出")
            break

        try:
            # 判断是否为 mm:ss 格式
            if ":" in frame_input:
                minutes, seconds = frame_input.split(":")
                start_time = int(minutes) * 60 + int(seconds)
                start_frame = int(start_time * fps)
                print(f"定位到时间 {int(minutes)}分{int(seconds)}秒 → 第 {start_frame} 帧")
            else:
                start_frame = int(frame_input)

            if not (0 <= start_frame < total_frames):
                print(f"错误：帧数必须在 0 到 {total_frames-1} 之间")
                continue

            end_frame = min(start_frame + 200, total_frames)
            actual_frame_count = end_frame - start_frame
            print(f"\n开始处理从第 {start_frame} 帧开始的 {actual_frame_count} 帧")

            window_name = "Frame Player - ←上一帧 →下一帧 Enter保存 q退出"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)

            saved_count = 0
            current_index = 0

            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            ret, first_frame = cap.read()
            if ret:
                h, w = first_frame.shape[:2]
                center_window(window_name, w, h, 1.5)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            print("操作说明：\n  ← 上一帧\n  → 下一帧\n  Enter 保存\n  q 退出\n  d 调试\n  备用：A/D键")

            while True:
                current_frame = start_frame + current_index
                cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
                ret, frame = cap.read()
                if not ret:
                    print(f"无法读取第 {current_frame} 帧")
                    break

                display = frame.copy()
                current_time = current_frame / fps
                cv2.putText(display, f"Frame: {current_frame} ({current_index+1}/{actual_frame_count})",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                cv2.putText(display, f"Time: {int(current_time//60):02d}:{int(current_time%60):02d}",
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                cv2.putText(display, f"Saved: {saved_count}",
                            (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
                cv2.imshow(window_name, display)

                key = cv2.waitKeyEx(0)

                if key in [ord('q'), ord('Q')]:
                    print("退出播放")
                    break
                elif key == 13:  # Enter
                    filename = os.path.join(output_dir, f"frame_{current_frame:06d}.jpg")
                    cv2.imwrite(filename, frame)
                    saved_count += 1
                    print(f"已保存第 {current_frame} 帧 (共 {saved_count} 帧)")
                elif key in [ord('d'), ord('D')]:
                    print(f"调试：键值={key}")
                elif key in [2424832, 65361, ord('a'), ord('A')]:  # ← 上一帧
                    if current_index > 0:
                        current_index -= 2
                        print(f"上一帧: {start_frame + current_index}")
                    else:
                        print("已经是第一帧")
                elif key in [2555904, 65363, ord('d'), ord('D')]:  # → 下一帧
                    if current_index < actual_frame_count - 1:
                        current_index += 2
                        print(f"下一帧: {start_frame + current_index}")
                    else:
                        print("已经是最后一帧")
                else:
                    print(f"未知按键: {key} (按d显示键值)")

            cv2.destroyAllWindows()
            print(f"\n段落完成，共保存 {saved_count} 帧图片至 {output_dir}")
            if input("\n是否继续处理其他帧段？(y/n): ").lower() != 'y':
                break

        except ValueError:
            print("请输入有效数字或时间格式 mm:ss，或 'q' 退出")
            continue

    cap.release()
    cv2.destroyAllWindows()

def main():
    print("=== 视频帧处理工具 ===")
    video_path = "/mnt/d/乒乓球演示动作/P23董阳阳（男）.MTS"
    process_video(video_path)

if __name__ == "__main__":
    main()