#import <Metal/Metal.h>
#include <stdbool.h>

/* The runtime can report an MLX GPU even when Metal exposes no devices
 * to this process. Opening a stream in that state aborts inside MLX. */
bool amatrix_mlx_has_device(void) {
  @autoreleasepool {
    NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
    bool available = devices.count > 0;
#if !__has_feature(objc_arc)
    [devices release];
#endif
    return available;
  }
}
