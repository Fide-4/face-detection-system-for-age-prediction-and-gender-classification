[app]
title = Age & Gender Detection
package.name = agegendetection
package.domain = org.example

source.dir = .
source.include_exts = py,png,jpg,kv,atlas,prototxt,pb,caffemodel

version = 0.1

requirements = python3,kivy,opencv,numpy,mysql-connector-python,python-dotenv

orientation = portrait
fullscreen = 0
android.permissions = CAMERA,INTERNET,WRITE_EXTERNAL_STORAGE,READ_EXTERNAL_STORAGE
android.api = 31
android.minapi = 21
android.ndk = 25b
android.accept_sdk_license = True

[buildozer]
log_level = 2
warn_on_root = 1
