#!/bin/sh
# Compile libfreenect pour Windows x64 (mingw) dans un conteneur Debian. Sortie : /dist/*.dll
set -e
apt-get update -qq >/dev/null
apt-get install -y -qq mingw-w64 cmake ninja-build git p7zip-full curl ca-certificates >/dev/null
cd /tmp
curl -sL -o libusb.7z https://github.com/libusb/libusb/releases/download/v1.0.27/libusb-1.0.27.7z
echo "libusb : $(sha256sum libusb.7z | cut -c1-16)… $(stat -c %s libusb.7z) octets"
7z x libusb.7z -olibusb -y >/dev/null
git clone -q --depth 1 https://github.com/OpenKinect/libfreenect.git
git -C libfreenect log --oneline -1
U=libfreenect/platform/windows/unistd.h
if ! grep -q "unsigned int sleep" $U; then
  printf '\n// POSIX sleep(3) en secondes : Windows n a que Sleep() en millisecondes (meme ajout que le correctif de kinect-senses).\nstatic unsigned int sleep(unsigned int seconds)\n{\n\tSleep(seconds * 1000);\n\treturn 0;\n}\n' >> $U
  echo "sleep() ajouté à unistd.h"
fi
LA=$(ls libusb/MinGW64/static/libusb-1.0.dll.a libusb/MinGW64/dll/libusb-1.0.dll.a 2>/dev/null | head -1)
echo "bibliothèque d'import : $LA"
cmake -G Ninja -S libfreenect -B build -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=x86_64-w64-mingw32-gcc -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++ \
  -DCMAKE_SHARED_LINKER_FLAGS="-static-libgcc -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic" \
  -DBUILD_EXAMPLES=OFF -DBUILD_FAKENECT=OFF -DBUILD_CPP=OFF -DBUILD_C_SYNC=ON -DBUILD_REDIST_PACKAGE=ON \
  -DBUILD_PYTHON=OFF -DBUILD_PYTHON2=OFF -DBUILD_PYTHON3=OFF \
  -DLIBUSB_1_INCLUDE_DIRS=/tmp/libusb/include -DLIBUSB_1_LIBRARIES=/tmp/$LA \
  -DTHREADS_PTHREADS_INCLUDE_DIR=/usr/x86_64-w64-mingw32/include \
  -DTHREADS_PTHREADS_WIN32_LIBRARY=/usr/x86_64-w64-mingw32/lib/libpthread.a >/tmp/cmake.log 2>&1 || { tail -25 /tmp/cmake.log; exit 1; }
cmake --build build -j >/tmp/build.log 2>&1 || { tail -40 /tmp/build.log; exit 1; }
find build -name "*.dll" -exec cp {} /dist/ \;
cp libusb/MinGW64/dll/libusb-1.0.dll /dist/
ls -la /dist
for f in /dist/libfreenect*.dll; do echo "== $f dépend de :"; x86_64-w64-mingw32-objdump -p $f | grep "DLL Name" | tr -s ' ' ; done
