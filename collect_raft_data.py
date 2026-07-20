import cv2
import os
import time

# Папки для сохранения
os.makedirs('dataset/left', exist_ok=True)
os.makedirs('dataset/right', exist_ok=True)

cap_left = cv2.VideoCapture(0)
cap_right = cv2.VideoCapture(1)

pair_count = 0
last_save_time = 0
AUTO_INTERVAL = 2.0  # секунды между авто-сохранением

print("SPACE = сохранить пару вручную")
print("A = авто-режим (каждые 2 сек)")
print("Q = выход")

auto_mode = False

while True:
    ret_l, frame_l = cap_left.read()
    ret_r, frame_r = cap_right.read()

    if not ret_l or not ret_r:
        break

    # Превью
    preview = cv2.hconcat([frame_l, frame_r])
    cv2.putText(preview, f'Pairs: {pair_count} | {"AUTO" if auto_mode else "MANUAL"}',
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow('Stereo Capture', preview)

    key = cv2.waitKey(1) & 0xFF

    # Авто-режим
    if auto_mode and (time.time() - last_save_time) >= AUTO_INTERVAL:
        save = True
    elif key == ord(' '):
        save = True
    else:
        save = False

    if key == ord('a'):
        auto_mode = not auto_mode
        print(f'Auto mode: {auto_mode}')

    if save:
        fname = f'{pair_count:04d}'
        cv2.imwrite(f'dataset/left/{fname}.png', frame_l)
        cv2.imwrite(f'dataset/right/{fname}.png', frame_r)
        pair_count += 1
        last_save_time = time.time()
        print(f'Saved pair {pair_count}')

    if key == ord('q'):
        break

cap_left.release()
cap_right.release()
cv2.destroyAllWindows()
print(f'Total pairs saved: {pair_count}')