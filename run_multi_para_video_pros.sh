#!/bin/bash
set -e
echo "Running"
# if you want to complete anotehr process first, you can uncomment the following line and replace 3200843 with the PID of the process you want to wait for.
# tail --pid=1138718 -f /dev/null && echo "waiting"
bash ./run_para_video_pro_copy_copy_copy.sh
bash ./run_para_video_pro.sh
bash ./run_para_video_pro_copy.sh
bash ./run_para_video_pro_copy_copy.sh