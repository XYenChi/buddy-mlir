#pragma once
#include <complex>
#include <type_traits>

extern thread_local int buddyLapackInfo;
inline void reportLapackInfo(int code) {
  if (buddyLapackInfo == 0)
    buddyLapackInfo = code;
}
template <class T> T adjoint(T value) { return value; }
template <class T> std::complex<T> adjoint(std::complex<T> value) {
  return std::conj(value);
}
