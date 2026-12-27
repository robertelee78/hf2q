// Loads the kernels taken out of an hf2q binary (check.py) on this macOS, runs one, and builds the rest.
// Exit code: 0 loaded and the result is right, 1 the library does not load, 2 the kernel failed or was wrong.
import Foundation
import Metal

let system = ProcessInfo.processInfo.operatingSystemVersionString
guard let device = MTLCreateSystemDefaultDevice() else {
  print("macOS \(system): no Metal GPU on this machine")
  exit(2)
}
print("macOS \(system), \(device.name)")
let bytes = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
  .withUnsafeBytes { DispatchData(bytes: $0) }
let library: MTLLibrary
do { library = try device.makeLibrary(data: bytes as __DispatchData) } catch {
  print("DOES NOT LOAD: \(error.localizedDescription)")
  exit(1)
}
print("LOADS: \(library.functionNames.count) functions")

do {
  let kernel = library.makeFunction(name: "elementwise_add_f32")!
  let pipeline = try device.makeComputePipelineState(function: kernel)
  let n = 1024
  let input = (0..<n).map { Float($0) }
  let a = device.makeBuffer(bytes: input, length: 4 * n)!
  let sum = device.makeBuffer(length: 4 * n)!
  var count = UInt32(n)
  let commands = device.makeCommandQueue()!.makeCommandBuffer()!
  let encoder = commands.makeComputeCommandEncoder()!
  encoder.setComputePipelineState(pipeline)
  encoder.setBuffer(a, offset: 0, index: 0)
  encoder.setBuffer(a, offset: 0, index: 1)
  encoder.setBuffer(sum, offset: 0, index: 2)
  encoder.setBytes(&count, length: 4, index: 3)
  encoder.dispatchThreads(
    MTLSize(width: n, height: 1, depth: 1),
    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
  encoder.endEncoding()
  commands.commit()
  commands.waitUntilCompleted()
  let got = sum.contents().bindMemory(to: Float.self, capacity: n)
  guard commands.error == nil, (0..<n).allSatisfy({ got[$0] == 2 * input[$0] }) else {
    print("WRONG RESULT: \(String(describing: commands.error))")
    exit(2)
  }
  print("elementwise_add_f32 ran, the result is right")
} catch {
  print("KERNEL DOES NOT BUILD: \(error.localizedDescription)")
  exit(2)
}

// For the record only: a hosted machine has another GPU than a user's Mac.
var built = 0
var constants = 0
var failed: [String] = []
for name in library.functionNames.sorted() {
  guard let function = library.makeFunction(name: name),
    !function.functionConstantsDictionary.values.contains(where: { $0.required })
  else {
    constants += 1
    continue
  }
  do {
    _ = try device.makeComputePipelineState(function: function)
    built += 1
  } catch {
    failed.append("\(name): \(error.localizedDescription.prefix(160))")
  }
}
print("kernels built \(built), need constants \(constants), failed \(failed.count)")
failed.prefix(40).forEach { print("  \($0)") }
