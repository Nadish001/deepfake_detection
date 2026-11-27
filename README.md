# Deepfake Detection Django Project

This Django project combines the original home page and the audio and video
detectors into one site:

- `/` — project home
- `/audio/` — audio deepfake detector
- `/video/` — video deepfake detector

The trained models and inference code remain in their original directories.
The Django views load the audio and video ML dependencies only when a file is
submitted.

## Run locally

For the complete audio and video ML stack, use Python 3.10 or 3.11. On Python
3.12+ (including 3.14), the requirements file installs Django and compatible
packages but skips TensorFlow, Keras, and `vit-keras`; video inference will not
be available in that environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Open `http://127.0.0.1:8000/`. Model inference requires the existing model
files and any dependencies required by their frameworks. The audio AST
feature extractor may download its pretrained Hugging Face model the first
time audio inference runs.

Uploaded files are temporarily stored under `media/uploads/` while they are
analyzed, then removed. Configure `SECRET_KEY`, `DEBUG`, and `ALLOWED_HOSTS`
appropriately before deployment; Django's development server is not intended
for production.

## Public access and security

The home page is public, but audio/video analysis requires an account. There is
no public registration; create a superuser with `createsuperuser`, then add
individual user accounts through `/admin/`. Passwords use Django's validators.
Uploaded files are limited to 50 MB, audio duration to 60 seconds, and video
duration to two minutes. Files are deleted after each analysis.

The Oracle Nginx configuration limits login requests to 5 per minute and
analysis requests to 3 per minute per IP, with a connection cap. These controls
reduce basic abuse; they do not stop a large distributed denial-of-service
attack. For a public service, use an edge provider such as a WAF/CDN and monitor
the VM.

Use HTTPS for real users. The Oracle boot/block volume is encrypted at rest by
the platform; uploaded files are plaintext while being analyzed but are
deleted afterward. HTTPS protects traffic between users and the VM.

## Oracle Cloud VM deployment

The included service and Nginx examples are in `deploy/oracle/`. An Ubuntu VM
with enough memory for both ML frameworks is recommended; the Always Free A1
shape is a possible option when available in your region and account quota.
Availability and free-tier limits can change, so confirm them in the Oracle
console before creating the instance.

1. Create an Ubuntu 22.04 VM, add an SSH key, and allow inbound TCP ports 22,
   80, and 443 in its Oracle network security rules. Ubuntu 22.04's Python 3.10
   supports the full requirements. Configure a DNS name to point to the VM;
   Let's Encrypt needs a public domain name for the HTTPS certificate.
2. Connect to the VM over SSH. Install Git, then make a **read-only GitHub
   deploy key** on the VM:

   ```bash
   sudo apt update
   sudo apt install -y git
   mkdir -p ~/.ssh
   chmod 700 ~/.ssh
   ssh-keygen -t ed25519 -N "" -C "deepfake-vm-read-only" \
     -f ~/.ssh/deepfake_github
   cat ~/.ssh/deepfake_github.pub
   ```

   Copy the displayed public key (the `.pub` file) into the private GitHub
   repository's Settings → Deploy keys. Leave **Allow write access** unchecked.
   Never copy or share the private key (`~/.ssh/deepfake_github`). Configure
   SSH to use this key:

   ```bash
   cat >> ~/.ssh/config <<'EOF'
   Host github-deepfake
     HostName github.com
     User git
     IdentityFile /home/ubuntu/.ssh/deepfake_github
     IdentitiesOnly yes
   EOF
   chmod 600 ~/.ssh/config
   ssh -T git@github-deepfake
   ```

   On first connection, check the displayed GitHub host fingerprint against
   GitHub's published SSH fingerprints before accepting it. Then clone:

   ```bash
   sudo mkdir -p /opt/deepfake-detection
   sudo chown ubuntu:www-data /opt/deepfake-detection
   git clone \
     git@github-deepfake:Nadish001/deepfake_detection.git \
     /opt/deepfake-detection
   ```

   Model weights are intentionally excluded from GitHub; the video model is
   about 1.14 GB and exceeds GitHub's regular file-size limit. Copy the three
   trained model files from your local project to the VM over SSH. From
   PowerShell in your local project directory, replace `<VM_IP>` with the VM's
   public IP:

   ```powershell
   scp ".\audio-deepfake-detection\model\cnn_ast_final.pth" ubuntu@<VM_IP>:/tmp/cnn_ast_final.pth
   scp ".\audio-deepfake-detection\model\best_threshold.npy" ubuntu@<VM_IP>:/tmp/best_threshold.npy
   scp ".\deep 1st code and out\fusion_model.h5" ubuntu@<VM_IP>:/tmp/fusion_model.h5
   ```

   On the VM, install them in the expected locations with restricted
   permissions, then verify their hashes:

   ```bash
   sudo install -D -o ubuntu -g www-data -m 640 /tmp/cnn_ast_final.pth \
     /opt/deepfake-detection/audio-deepfake-detection/model/cnn_ast_final.pth
   sudo install -D -o ubuntu -g www-data -m 640 /tmp/best_threshold.npy \
     /opt/deepfake-detection/audio-deepfake-detection/model/best_threshold.npy
   sudo install -D -o ubuntu -g www-data -m 640 /tmp/fusion_model.h5 \
     "/opt/deepfake-detection/deep 1st code and out/fusion_model.h5"
   cd /opt/deepfake-detection
   bash deploy/oracle/check-models.sh
   sudo rm /tmp/cnn_ast_final.pth /tmp/best_threshold.npy /tmp/fusion_model.h5
   ```

   The systemd service runs the same model check before every start. Do not copy
   the dataset, old uploads, plots, or `.venv`.
3. Install Python, Nginx, and the OS libraries needed by OpenCV and audio:

   ```bash
   sudo apt update
   sudo apt install -y python3 python3-venv python3-dev \
     build-essential nginx ffmpeg libsndfile1 libgl1 libglib2.0-0
   ```

4. From `/opt/deepfake-detection`, create the environment, install dependencies,
   and initialize Django:

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install --upgrade pip
   .venv/bin/pip install -r requirements.txt
   .venv/bin/python manage.py migrate
   .venv/bin/python manage.py collectstatic --noinput
   .venv/bin/python manage.py createsuperuser
   chmod 600 db.sqlite3
   ```

5. Create `/etc/deepfake-detection.env` with `DJANGO_SECRET_KEY` set to a
   generated secret, `DJANGO_DEBUG=False`, `DJANGO_USE_HTTPS=False` for the
   initial certificate setup, and `DJANGO_ALLOWED_HOSTS` set to the domain.
   Generate a key with
   `.venv/bin/python -c 'from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())'`.
   Restrict the env-file permissions:

   ```bash
   sudo chmod 600 /etc/deepfake-detection.env
   ```

6. Replace `your-domain.example` in `deploy/oracle/nginx.conf` with your domain.
   Install the Nginx rate-limit config and site config, then install the
   systemd service:

   ```bash
   sudo cp deploy/oracle/ratelimit.conf /etc/nginx/conf.d/deepfake-ratelimit.conf
   sudo cp deploy/oracle/nginx.conf /etc/nginx/sites-available/deepfake-detection
   sudo cp deploy/oracle/deepfake-detection.service \
     /etc/systemd/system/deepfake-detection.service
   sudo rm -f /etc/nginx/sites-enabled/default
   sudo ln -s /etc/nginx/sites-available/deepfake-detection \
     /etc/nginx/sites-enabled/deepfake-detection
   sudo nginx -t
   sudo systemctl daemon-reload
   sudo systemctl enable --now deepfake-detection nginx
   ```

7. Install a TLS certificate, enable HTTPS in Django, and restart the app:

   ```bash
   sudo apt install -y certbot python3-certbot-nginx
   sudo certbot --nginx -d your-domain.example
   sudo nano /etc/deepfake-detection.env
   ```

   Set `DJANGO_USE_HTTPS=True` and `DJANGO_HSTS_SECONDS=31536000` in the env
   file, then run `sudo systemctl restart deepfake-detection`. Do not sign in
   over HTTP during the temporary certificate-setup stage.

The service example assumes the Linux account is named `ubuntu` and the project
path is `/opt/deepfake-detection`; adjust those values if needed. The free VM
uses CPU inference, so video analysis can take a while. Keep uploads on the VM's
persistent disk and back them up if they must be retained. Add HTTPS before
using the site for real users.
