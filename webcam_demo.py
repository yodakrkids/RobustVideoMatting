#!/usr/bin/env python3

import cv2
import torch
import numpy as np
from model import MattingNetwork
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-checkpoint', type=str, default='model/rvm_mobilenetv3.pth')
    parser.add_argument('--model-type', type=str, default='mobilenetv3', choices=['mobilenetv3', 'resnet50'])
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--webcam-id', type=int, default=0)
    args = parser.parse_args()

    print(f"디바이스: {args.device}")
    print(f"모델 타입: {args.model_type}")
    print(f"웹캠 ID: {args.webcam_id}")

    # 모델 로드
    model = MattingNetwork(args.model_type).eval()
    model.load_state_dict(torch.load(args.model_checkpoint, map_location=args.device))
    model = model.to(args.device)
    print("✓ 모델 로드 완료")

    # 웹캠 초기화
    cap = cv2.VideoCapture(args.webcam_id)
    if not cap.isOpened():
        print(f"✗ 웹캠 {args.webcam_id}을 열 수 없습니다.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("✓ 웹캠 초기화 완료")

    print("\n조작법:")
    print("- 'q' 키: 종료")
    print("- 'b' 키: 배경 변경 (검정/투명)")
    print("- ESC: 종료")

    # 상태 변수
    rec = [None] * 4  # 순환 버퍼
    background_mode = 0  # 0: 투명, 1: 검정 배경

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("웹캠에서 프레임을 읽을 수 없습니다.")
                break

            # 프레임 전처리
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_tensor = torch.from_numpy(frame).permute(2, 0, 1).float().div(255).unsqueeze(0).to(args.device)

            # 추론
            with torch.no_grad():
                fgr, pha, *rec = model(frame_tensor, *rec)

            # 후처리
            pha = pha.squeeze().cpu().numpy()
            fgr = fgr.squeeze().permute(1, 2, 0).cpu().numpy()

            # 배경 설정
            if background_mode == 0:
                # 투명 배경 (알파 채널로 표시)
                alpha_3ch = np.stack([pha] * 3, axis=2)
                result = fgr * alpha_3ch
            else:
                # 검정 배경
                result = fgr * np.stack([pha] * 3, axis=2)

            # 화면에 표시
            result_bgr = cv2.cvtColor((result * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            original_bgr = cv2.cvtColor((frame_tensor.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            
            # 원본과 결과를 나란히 표시
            combined = np.hstack([original_bgr, result_bgr])
            
            # 텍스트 추가
            cv2.putText(combined, 'Original', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(combined, 'Matting Result', (original_bgr.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(combined, f'Background: {"Transparent" if background_mode == 0 else "Black"}', (10, combined.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(combined, 'Press Q to quit, B to change background', (10, combined.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow('RobustVideoMatting - Webcam Demo', combined)

            # 키 입력 처리
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'q' 또는 ESC
                break
            elif key == ord('b'):  # 'b' - 배경 변경
                background_mode = 1 - background_mode
                print(f"배경 모드 변경: {'투명' if background_mode == 0 else '검정'}")

    except KeyboardInterrupt:
        print("\n사용자에 의해 중단됨")
    except Exception as e:
        print(f"오류 발생: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("✓ 정리 완료")

if __name__ == '__main__':
    main()