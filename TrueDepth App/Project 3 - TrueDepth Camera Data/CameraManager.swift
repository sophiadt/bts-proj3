import AVFoundation
import Combine
import CoreImage
import MediaPipeTasksVision
import UIKit
import os
import simd

final class CameraManager: NSObject, ObservableObject, AVCaptureDataOutputSynchronizerDelegate {
    let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let depthOutput = AVCaptureDepthDataOutput()
    private var synchronizer: AVCaptureDataOutputSynchronizer?
    private let queue = DispatchQueue(label: "capture.queue", autoreleaseFrequency: .workItem)
    private var latestDepth: AVDepthData?
    private var latestPixelBuffer: CVPixelBuffer?
    private var frameCount = 0
    private var landmarker: FaceLandmarker?
    private var videoLandmarker: FaceLandmarker?
    private var recording = false            // only touched on visionQueue
    private let visionQueue = DispatchQueue(label: "vision.queue", qos: .userInitiated, autoreleaseFrequency: .workItem)
    private var visionBusy = false            // only touched on `queue`
    private var wantRGB = false
    private var recStart: Double = 0
    private var lastTimestampMs = -1
    private var recMisses = 0
    private var recFrames: [(t: Double, pts: [SIMD3<Float>?], bs: [Float], raw: Int?)] = []
    private var recIntrinsics: Intrinsics?
    private let ciContext = CIContext()
    // raw RGB + depth saving while recording (all of these are only touched on visionQueue)
    private var recDir: URL?
    private var recRaw = false
    private var recBlendNames: [String] = []
    private var recMeta: [String: Any] = [:]
    private var rawSeen = 0
    private var rawSaved = 0
    private var rawDropped = 0
    private var rawPending = 0
    private let rawEvery = 2                 // save every 2nd processed frame
    private let rawQueue = DispatchQueue(label: "raw.queue", qos: .utility, autoreleaseFrequency: .workItem)
    private let rawCI = CIContext()
    private var wantRaw = false
    // burst depth: several depth frames per pose, merged into one steadier depth map (all on `queue`)
    private let burstCount = 16
    private var burstTarget = 0
    private var burstFrames: [[Float]] = []
    private var burstPixelBuffer: CVPixelBuffer?       // colour frame from the middle of the burst
    private var burstDone: (([[Float]], CVPixelBuffer?) -> Void)?
    private var burstLandmarks: [[[Float]]] = []        // live 2D landmarks (MediaPipe x, y) seen during a burst, on `queue`
    private var burstLandmarksByPose: [String: [[[Float]]]] = [:]
    private var currentBurstPose: String?
    private var lastSessionDir: URL?

    // Session names follow the repo's capture ids (captures/README.md):
    // <subject>_<UTC yyyyMMdd'T'HHmmss'Z'>_<mode>, e.g. s01_20261110T212937Z_burst.
    // The subject is an anonymous code typed in ContentView; names never go in the repo.
    var subjectID = "s00" { didSet { subjectID = CameraManager.cleanSubject(subjectID) } }

    static func cleanSubject(_ s: String) -> String {
        let kept = s.lowercased().filter { $0.isASCII && ($0.isLetter || $0.isNumber) }
        return kept.isEmpty ? "s00" : String(kept)
    }

    /// The repo only accepts anonymous codes like s01 (tools/ingest_capture.py refuses others).
    static func isValidSubject(_ s: String) -> Bool {
        s.range(of: "^s[0-9]{2,}$", options: .regularExpression) != nil
    }

    private static let stampFormatter: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone(identifier: "UTC")
        f.dateFormat = "yyyyMMdd'T'HHmmss'Z'"
        return f
    }()

    @Published var status = "Starting..."
    @Published var saveMessage = ""
    @Published var prompt = ""
    @Published var isCapturing = false
    @Published var isRecording = false
    @Published var meshPoints: [CGPoint] = []   // live face landmarks, 0...1 in the upright image
    @Published var rgbImage: UIImage?
    @Published var meshValid: [Bool] = []       // false = no depth (or outside the frame) for that landmark
    @Published var faceStatus = "NO FACE"
    @Published var faceOK = false
    @Published var showRGB = false { didSet { wantRGB = showRGB } }
    @Published var saveRaw = false { didSet { wantRaw = saveRaw } }
    lazy var meshEdges: [(Int, Int)] = FaceLandmarker.tesselationConnections().map { (Int($0.start), Int($0.end)) }
    @Published var depthImage: UIImage?
    @Published var savedFiles: [URL] = []
    // Capture quality and coverage. // UNTESTED (written without Xcode): see docs/app_capture_ux.md
    @Published var distanceMM: Float?                       // nose depth in the live view
    @Published var coverage: [String: Float] = [:]          // region -> best valid-depth share over this session's poses
    @Published var review: [PoseReview] = []                // one line per pose of the session
    @Published var clouds: [String: CloudPreviewData] = [:] // each pose's cloud, for the 3D look
    @Published var currentPose = ""                         // the pose being asked for, "" when idle
    // Guided session state machine (UNTESTED, written without Xcode: see docs/app_capture_ux.md)
    @Published var stage: GuidedStage = .idle {
        didSet { isCapturing = stage != .idle; poseForReady = stage.pose ?? ""; currentPose = poseForReady; stageChanged() }
    }
    @Published var isReady = false                          // the live view meets the pose's conditions
    @Published var readyHint = ""                           // what to change, in words
    @Published var holdProgress = 0.0                       // 0...1 of the hold that triggers the shot
    @Published var autoCapture = true                       // shoot by itself after a steady hold; off = the Capture button only
    @Published var autoKeepIn: Double?                      // seconds until a clean shot is kept on its own
    private var poseForReady = ""                           // read on visionQueue
    private var readySince: Date?
    private var keepWork: DispatchWorkItem?
    @Published private(set) var sessionPoses: [String] = []
    private var returnToSummary = false
    static let holdSeconds = 1.0
    static let autoKeepSeconds = 1.8
    static let poseText: [String: String] = [
        "front": "Look straight at the phone",
        "left": "Turn your head to YOUR LEFT, about 30°, and keep your whole face in the frame",
        "right": "Turn your head to YOUR RIGHT, about 30°, and keep your whole face in the frame",
        "up": "Tilt your head back so the phone sees under your jaw, whole face still in the frame",
        "down": "Tilt your chin down so the phone sees your forehead, whole face still in the frame"
    ]
    static let poseTitle: [String: String] = ["front": "Front", "left": "Left", "right": "Right", "up": "Under the jaw", "down": "Forehead"]

    private struct Intrinsics { let fx: Float; let fy: Float; let cx: Float; let cy: Float }

    private enum FuseError: LocalizedError {
        case notLoaded, noFace
        var errorDescription: String? {
            switch self {
            case .notLoaded: return "MediaPipe not loaded"
            case .noFace: return "NO FACE FOUND"
            }
        }
    }

    func start() {
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else {
                DispatchQueue.main.async { self.status = "Camera permission denied" }
                return
            }
            self.queue.async {
                self.configure()
                self.session.startRunning()
                self.setupLandmarker()
            }
        }
    }

    private func setupLandmarker() {
        guard let path = Bundle.main.path(forResource: "face_landmarker", ofType: "task") else {
            DispatchQueue.main.async { self.saveMessage = "face_landmarker.task is not in the app bundle" }
            return
        }
        do {
            let options = FaceLandmarkerOptions()
            options.baseOptions.modelAssetPath = path
            options.runningMode = .image
            options.numFaces = 1
            options.outputFaceBlendshapes = true
            landmarker = try FaceLandmarker(options: options)
            let vopts = FaceLandmarkerOptions()
            vopts.baseOptions.modelAssetPath = path
            vopts.runningMode = .video
            vopts.numFaces = 1
            vopts.outputFaceBlendshapes = true
            videoLandmarker = try FaceLandmarker(options: vopts)
        } catch {
            DispatchQueue.main.async { self.saveMessage = "MediaPipe failed to load: \(error.localizedDescription)" }
        }
    }

    private func width(_ f: AVCaptureDevice.Format) -> Int32 {
        CMVideoFormatDescriptionGetDimensions(f.formatDescription).width
    }

    private func configure() {
        guard let device = AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front),
              let input = try? AVCaptureDeviceInput(device: device) else {
            DispatchQueue.main.async { self.status = "No TrueDepth camera found" }
            return
        }

        session.beginConfiguration()
        session.sessionPreset = .inputPriority
        session.addInput(input)

        videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        session.addOutput(videoOutput)
        session.addOutput(depthOutput)
        depthOutput.isFilteringEnabled = false   // raw, unsmoothed depth

        do {
            try device.lockForConfiguration()
            let candidates = device.formats.filter { !$0.supportedDepthDataFormats.isEmpty }
            if let best = candidates.max(by: { width($0) < width($1) }) {
                device.activeFormat = best
                let depthFormats = best.supportedDepthDataFormats.filter {
                    let t = CMFormatDescriptionGetMediaSubType($0.formatDescription)
                    return t == kCVPixelFormatType_DepthFloat32 || t == kCVPixelFormatType_DepthFloat16
                }
                if let d = depthFormats.max(by: { width($0) < width($1) }) {
                    device.activeDepthDataFormat = d
                }
            }
            device.unlockForConfiguration()
        } catch {
            DispatchQueue.main.async { self.status = "Config error: \(error.localizedDescription)" }
        }

        synchronizer = AVCaptureDataOutputSynchronizer(dataOutputs: [videoOutput, depthOutput])
        synchronizer?.setDelegate(self, queue: queue)
        session.commitConfiguration()
    }

    func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer,
                                didOutput collection: AVCaptureSynchronizedDataCollection) {
        guard let syncedDepth = collection.synchronizedData(for: depthOutput) as? AVCaptureSynchronizedDepthData,
              let syncedVideo = collection.synchronizedData(for: videoOutput) as? AVCaptureSynchronizedSampleBufferData,
              !syncedDepth.depthDataWasDropped, !syncedVideo.sampleBufferWasDropped else { return }

        var depth = syncedDepth.depthData
        if depth.depthDataType != kCVPixelFormatType_DepthFloat32 {
            depth = depth.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
        }
        latestDepth = depth
        latestPixelBuffer = CMSampleBufferGetImageBuffer(syncedVideo.sampleBuffer)
        if burstTarget > 0 {
            burstFrames.append(depthArray(depth.depthDataMap).data)
            if burstFrames.count == max(1, burstTarget / 2) { burstPixelBuffer = latestPixelBuffer }
            if burstFrames.count >= burstTarget { finishBurst() }
        }
        // Face detection runs on its own queue so it never blocks the camera.
        // If it is still busy with the previous frame, this frame is skipped.
        if !visionBusy, let pb = latestPixelBuffer {
            visionBusy = true
            let t = CMTimeGetSeconds(syncedDepth.timestamp)
            let frameDepth = depth
            visionQueue.async {
                self.processVision(depth: frameDepth, pixelBuffer: pb, time: t)
                self.queue.async { self.visionBusy = false }
            }
        }

        let map = depth.depthDataMap
        let w = CVPixelBufferGetWidth(map), h = CVPixelBufferGetHeight(map)
        CVPixelBufferLockBaseAddress(map, .readOnly)
        let rowBytes = CVPixelBufferGetBytesPerRow(map)
        let row = CVPixelBufferGetBaseAddress(map)!.advanced(by: (h / 2) * rowBytes)
        let center = row.assumingMemoryBound(to: Float32.self)[w / 2]
        CVPixelBufferUnlockBaseAddress(map, .readOnly)

        let text = String(format: "Depth %dx%d | center %.0f mm | filtered: %@",
                          w, h, center * 1000, depth.isDepthDataFiltered ? "yes" : "no")

        frameCount += 1
        let image = (frameCount % 3 == 0 && !wantRGB) ? makeDepthImage(map) : nil
        DispatchQueue.main.async {
            self.status = text
            if let image = image { self.depthImage = image }
        }
    }

    // Grayscale depth view: near = bright, far = dark (0.15 m to 0.8 m)
    private func makeDepthImage(_ map: CVPixelBuffer) -> UIImage? {
        let w = CVPixelBufferGetWidth(map), h = CVPixelBufferGetHeight(map)
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        let rowBytes = CVPixelBufferGetBytesPerRow(map)
        let base = CVPixelBufferGetBaseAddress(map)!
        var pixels = [UInt8](repeating: 0, count: w * h)
        let nearM: Float = 0.15, farM: Float = 0.8
        for y in 0..<h {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float32.self)
            for x in 0..<w {
                let d = row[x]
                if d.isFinite && d > 0 {
                    let t = 1 - min(max((d - nearM) / (farM - nearM), 0), 1)
                    pixels[y * w + x] = UInt8(t * 255)
                }
            }
        }
        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
              let cg = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8,
                               bytesPerRow: w, space: CGColorSpaceCreateDeviceGray(),
                               bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                               provider: provider, decode: nil, shouldInterpolate: false,
                               intent: .defaultIntent) else { return nil }
        return UIImage(cgImage: cg, scale: 1, orientation: .leftMirrored)
    }

    // MARK: - Depth + MediaPipe fusion

    private func depthArray(_ map: CVPixelBuffer) -> (data: [Float], w: Int, h: Int) {
        let w = CVPixelBufferGetWidth(map), h = CVPixelBufferGetHeight(map)
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        let rowBytes = CVPixelBufferGetBytesPerRow(map)
        let base = CVPixelBufferGetBaseAddress(map)!
        var out = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float32.self)
            for x in 0..<w { out[y * w + x] = row[x] }
        }
        return (out, w, h)
    }

    private func scaledIntrinsics(_ cal: AVCameraCalibrationData?, depthWidth: Int) -> Intrinsics? {
        guard let cal = cal else { return nil }
        let m = cal.intrinsicMatrix
        let ref = cal.intrinsicMatrixReferenceDimensions
        let s = Float(depthWidth) / Float(ref.width)
        return Intrinsics(fx: m.columns.0.x * s, fy: m.columns.1.y * s,
                          cx: m.columns.2.x * s, cy: m.columns.2.y * s)
    }

    // Median of valid depths in a 3x3 patch (meters). If that patch has no depth
    // (eyes, nostrils, hair edge), look in a 7x7 patch. nil if there is none.
    private func sampleDepth(_ d: [Float], _ w: Int, _ h: Int, _ u: Float, _ v: Float) -> Float? {
        guard u.isFinite, v.isFinite else { return nil }
        let ui = min(max(Int(u.rounded()), 0), w - 1)
        let vi = min(max(Int(v.rounded()), 0), h - 1)
        for r in [1, 3] {
            var vals: [Float] = []
            for y in max(vi - r, 0)...min(vi + r, h - 1) {
                for x in max(ui - r, 0)...min(ui + r, w - 1) {
                    let z = d[y * w + x]
                    if z.isFinite && z > 0 { vals.append(z) }
                }
            }
            if !vals.isEmpty {
                vals.sort()
                let n = vals.count
                return n % 2 == 1 ? vals[n / 2] : (vals[n / 2 - 1] + vals[n / 2]) / 2
            }
        }
        return nil
    }

    // The 52 blendshape scores MediaPipe returns with the landmarks (names + scores, same order)
    private func blendshapes(_ result: FaceLandmarkerResult) -> (names: [String], scores: [Float])? {
        guard let cats = result.faceBlendshapes.first?.categories, !cats.isEmpty else { return nil }
        return (cats.map { $0.categoryName ?? "" }, cats.map { $0.score })
    }

    // Distance between the pupils in mm. Used to check the depth scale (adults are roughly 54-74 mm).
    // Falls back to the midpoints of the eye corners if the iris points have no depth.
    private func pupilDistance(_ pts: [SIMD3<Float>?]) -> (mm: Float, source: String)? {
        guard pts.count > 473 else { return nil }
        if let a = pts[468], let b = pts[473] { return (simd_distance(a, b), "iris") }
        if let a1 = pts[33], let a2 = pts[133], let b1 = pts[362], let b2 = pts[263] {
            return (simd_distance((a1 + a2) / 2, (b1 + b2) / 2), "eye corners (approx)")
        }
        return nil
    }

    // Lens distortion data from the camera calibration (saved only, never applied)
    private func lensMeta(_ cal: AVCameraCalibrationData?) -> [String: Any] {
        guard let cal = cal else { return [:] }
        func floats(_ d: Data?) -> [Double] {
            guard let d = d else { return [] }
            return d.withUnsafeBytes { raw in
                Array(raw.bindMemory(to: Float32.self)).map { Double($0) }
            }
        }
        return [
            "lens_distortion_center_x": Double(cal.lensDistortionCenter.x),
            "lens_distortion_center_y": Double(cal.lensDistortionCenter.y),
            "lens_distortion_lookup": floats(cal.lensDistortionLookupTable),
            "lens_distortion_inverse_lookup": floats(cal.inverseLensDistortionLookupTable),
            "pixel_size_mm": Double(cal.pixelSize)
        ]
    }

    // Turns the sensor-native frame upright for MediaPipe, NOT mirrored.
    // .leftMirrored rotates it upright but also mirrors it; the flip after it undoes the
    // mirror, so MediaPipe's left/right landmarks (33 = the person's own right eye) and
    // blendshapes land on the right side of the face. Depth lookups use column = lm.y,
    // row = 1 - lm.x to match.
    // maxSide shrinks the result (landmarks are normalized, so size does not matter).
    private func uprightBuffer(from pb: CVPixelBuffer, maxSide: CGFloat? = nil) -> CVPixelBuffer? {
        var img = CIImage(cvPixelBuffer: pb).oriented(.leftMirrored)
        img = img.transformed(by: CGAffineTransform(translationX: -img.extent.origin.x,
                                                    y: -img.extent.origin.y))
        img = img.transformed(by: CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: img.extent.width, ty: 0))
        if let m = maxSide {
            let sc = m / max(img.extent.width, img.extent.height)
            if sc < 1 { img = img.transformed(by: CGAffineTransform(scaleX: sc, y: sc)) }
        }
        let ow = Int(img.extent.width.rounded()), oh = Int(img.extent.height.rounded())
        var created: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]
        CVPixelBufferCreate(kCFAllocatorDefault, ow, oh, kCVPixelFormatType_32BGRA,
                            attrs as CFDictionary, &created)
        guard let out = created else { return nil }
        ciContext.render(img, to: out)
        return out
    }

    private func landmarks3D(pixelBuffer pb: CVPixelBuffer, depth: [Float], dw: Int, dh: Int,
                             k: Intrinsics) throws -> (pts: [SIMD3<Float>?], blend: (names: [String], scores: [Float])?) {
        guard let landmarker = landmarker else { throw FuseError.notLoaded }
        guard let upright = uprightBuffer(from: pb) else { throw FuseError.noFace }
        let image = try MPImage(pixelBuffer: upright)
        let result = try landmarker.detect(image: image)
        guard let lms = result.faceLandmarks.first else { throw FuseError.noFace }
        let points = lms.map { lm -> SIMD3<Float>? in
            // The upright image is the depth map's transpose, flipped left-right:
            // depth column = lm.y, depth row = 1 - lm.x
            let u = lm.y * Float(dw), v = (1 - lm.x) * Float(dh)
            guard let z = sampleDepth(depth, dw, dh, u, v) else { return nil }
            return SIMD3<Float>((u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z) * 1000
        }
        return (points, blendshapes(result))
    }
    
    // All depth pixels inside a box around the landmarks (mm), like clean_face.py
    private func faceCrop(depth: [Float], dw: Int, dh: Int, k: Intrinsics,
                          lm: [SIMD3<Float>]) -> [SIMD3<Float>] {
        guard !lm.isEmpty else { return [] }
        let minX = lm.map { $0.x }.min()! - 15, maxX = lm.map { $0.x }.max()! + 15
        let minY = lm.map { $0.y }.min()! - 15, maxY = lm.map { $0.y }.max()! + 15
        let minZ = lm.map { $0.z }.min()! - 40, maxZ = lm.map { $0.z }.max()! + 40
        var out: [SIMD3<Float>] = []
        for v in 0..<dh {
            for u in 0..<dw {
                let z = depth[v * dw + u]
                guard z.isFinite && z > 0 else { continue }
                let zm = z * 1000
                guard zm > minZ && zm < maxZ else { continue }
                let x = (Float(u) - k.cx) * zm / k.fx
                let y = (Float(v) - k.cy) * zm / k.fy
                if x > minX && x < maxX && y > minY && y < maxY {
                    out.append(SIMD3<Float>(x, y, zm))
                }
            }
        }
        return out
    }

    private func plyString(_ pts: [SIMD3<Float>]) -> String {
        var s = "ply\nformat ascii 1.0\nelement vertex \(pts.count)\n"
        s += "property float x\nproperty float y\nproperty float z\nend_header\n"
        for p in pts { s += String(format: "%.2f %.2f %.2f\n", p.x, p.y, p.z) }
        return s
    }

    // MARK: - Saving

    // Call only on `queue`.
    private func writeFrame(prefix: String, dir: URL, depthOverride: [Float]? = nil,
                            burstFrames nBurst: Int = 1,
                            pixelOverride: CVPixelBuffer? = nil,
                            burstLandmarks2D: [[[Float]]]? = nil) throws -> (files: [URL], report: String) {
        guard let depth = latestDepth, let pb = pixelOverride ?? latestPixelBuffer else {
            throw NSError(domain: "save", code: 0, userInfo: [NSLocalizedDescriptionKey: "No frame yet"])
        }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        // RGB as JPEG
        let ci = CIImage(cvPixelBuffer: pb)
        let ctx = CIContext()
        guard let cg = ctx.createCGImage(ci, from: ci.extent),
              let jpg = UIImage(cgImage: cg).jpegData(compressionQuality: 0.92) else {
            throw NSError(domain: "save", code: 1, userInfo: [NSLocalizedDescriptionKey: "RGB encode failed"])
        }
        let rgbURL = dir.appendingPathComponent("\(prefix)rgb.jpg")
        try jpg.write(to: rgbURL)
        // Upright, unmirrored copy for viewing. rgb.jpg stays sensor-native (sideways)
        // because it shares the depth map's pixel grid.
        var uprightURL: URL?
        if let up = uprightBuffer(from: pb),
           let ucg = ctx.createCGImage(CIImage(cvPixelBuffer: up), from: CIImage(cvPixelBuffer: up).extent),
           let ujpg = UIImage(cgImage: ucg).jpegData(compressionQuality: 0.92) {
            let url = dir.appendingPathComponent("\(prefix)rgb_upright.jpg")
            try ujpg.write(to: url)
            uprightURL = url
        }

        // Raw depth: float32 meters, row-major
        let (rawArr, w, h) = depthArray(depth.depthDataMap)
        var arr = rawArr
        var merged = 1
        if let o = depthOverride, o.count == rawArr.count {      // per-pixel median of the burst
            arr = o
            merged = nBurst
        }
        let depthURL = dir.appendingPathComponent("\(prefix)depth_\(w)x\(h)_float32_m.bin")
        let depthData = arr.withUnsafeBufferPointer { Data(buffer: $0) }
        try depthData.write(to: depthURL)
        var files = [rgbURL, depthURL]
        if let u = uprightURL { files.append(u) }

        // MediaPipe + fusion
        let k = scaledIntrinsics(depth.cameraCalibrationData, depthWidth: w)
        var pts: [SIMD3<Float>?] = []
        var blend: (names: [String], scores: [Float])?
        var report: String
        if let k = k {
            do {
                let fused = try landmarks3D(pixelBuffer: pb, depth: arr, dw: w, dh: h, k: k)
                pts = fused.pts
                blend = fused.blend
                let valid = pts.compactMap { $0 }
                report = "\(valid.count)/\(pts.count) with depth"
                if pts.count > 263 {
                    if let nose = pts[1] { report += String(format: " | nose %.0f mm", nose.z) }
                    if let a = pts[33], let b = pts[263] {
                        report += String(format: " | eyes %.1f mm", simd_distance(a, b))
                    }
                    if let p = pupilDistance(pts) {
                        report += String(format: " | pupils %.1f mm", p.mm)
                    }
                }
            } catch {
                report = error.localizedDescription
            }
        } else {
            report = "no camera calibration data"
        }

        if !pts.isEmpty, let k = k {
            let valid = pts.compactMap { $0 }
            let jsonArr: [Any] = pts.map { (p: SIMD3<Float>?) -> Any in
                if let p = p { return [Double(p.x), Double(p.y), Double(p.z)] }
                return NSNull()
            }
            let lmURL = dir.appendingPathComponent("\(prefix)landmarks_3d_mm.json")
            try JSONSerialization.data(withJSONObject: jsonArr, options: []).write(to: lmURL)
            let lmPly = dir.appendingPathComponent("\(prefix)landmarks.ply")
            try plyString(valid).write(to: lmPly, atomically: true, encoding: .utf8)
            let crop = faceCrop(depth: arr, dw: w, dh: h, k: k, lm: valid)
            let cropPly = dir.appendingPathComponent("\(prefix)face_crop.ply")
            try plyString(crop).write(to: cropPly, atomically: true, encoding: .utf8)
            files += [lmURL, lmPly, cropPly]
            // The 2D landmarks of every live frame seen during the burst. pipeline/capture.py takes their median over
            // the frames and lifts it once against the merged depth (landmarks_burst_2d.json), which cuts the jitter
            // that pins single-frame landmarks. Same x, y as the app reads them (column = y * width, row = (1 - x) * height).
            if let frames2D = burstLandmarks2D, frames2D.count >= 3 {
                let root: [String: Any] = ["format": 1, "frames": frames2D.count, "landmarks_2d": frames2D,
                                           "convention": "MediaPipe normalised x, y as returned; column = y * depth_width, row = (1 - x) * depth_height"]
                let burstURL = dir.appendingPathComponent("\(prefix)landmarks_burst_2d.json")
                try JSONSerialization.data(withJSONObject: root, options: []).write(to: burstURL)
                files.append(burstURL)
            }
        }

        // Intrinsics + metadata
        var meta: [String: Any] = [
            "pose": prefix.isEmpty ? "single" : String(prefix.dropLast()),
            "timestamp": Date().timeIntervalSince1970,
            "depth_width": w, "depth_height": h,
            "rgb_width": CVPixelBufferGetWidth(pb), "rgb_height": CVPixelBufferGetHeight(pb),
            "depth_filtered": depth.isDepthDataFiltered,
            "depth_frames_merged": merged,
            "depth_merge": merged > 1 ? "per-pixel median" : "none",
            "mediapipe_report": report
        ]
        if let cal = depth.cameraCalibrationData {
            let m = cal.intrinsicMatrix
            let d = cal.intrinsicMatrixReferenceDimensions
            meta["fx"] = Double(m.columns.0.x); meta["fy"] = Double(m.columns.1.y)
            meta["cx"] = Double(m.columns.2.x); meta["cy"] = Double(m.columns.2.y)
            meta["intrinsics_ref_width"] = Double(d.width)
            meta["intrinsics_ref_height"] = Double(d.height)
            meta.merge(lensMeta(cal)) { a, _ in a }
        }
        if let p = pupilDistance(pts) {
            meta["pupil_distance_mm"] = Double(p.mm)
            meta["pupil_source"] = p.source
        }
        // Capture quality for this pose: judged here, on its own, and written for the pipeline to read.
        if let k = k, !pts.isEmpty {
            let q = CaptureQA.analyse(points: pts, depth: arr, width: w, height: h, fx: k.fx, fy: k.fy, cx: k.cx, cy: k.cy,
                                      blendNames: blend?.names ?? [], blendScores: blend?.scores ?? [])
            meta["qa"] = q.dictionary
            let poseName = prefix.isEmpty ? "single" : String(prefix.dropLast())
            let cloud = CaptureQA.cloud(depth: arr, width: w, height: h, fx: k.fx, fy: k.fy, cx: k.cx, cy: k.cy,
                                        nose: pts.count > 1 ? pts[1] : nil)
            let lm = pts
            DispatchQueue.main.async { self.recordPose(poseName, qa: q, cloud: cloud, landmarks: lm) }
        }
        if let b = blend {
            var dict: [String: Double] = [:]
            for (n, sc) in zip(b.names, b.scores) { dict[n] = Double(sc) }
            meta["blendshapes"] = dict
        }
        let metaURL = dir.appendingPathComponent("\(prefix)meta.json")
        try JSONSerialization.data(withJSONObject: meta, options: .prettyPrinted).write(to: metaURL)
        files.append(metaURL)

        return (files, report)
    }

    // mode: photo, guided, burst or record (the last part of the capture id)
    private func newSessionDir(mode: String) -> URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let stamp = CameraManager.stampFormatter.string(from: Date())
        return docs.appendingPathComponent("\(subjectID)_\(stamp)_\(mode)")
    }

    // capture.json: subject, mode and time for tools/ingest_capture.py, all read
    // back from the folder name so the name and the manifest cannot disagree.
    private func writeManifest(dir: URL, views: [String], framesMerged: Int) -> URL? {
        let id = dir.lastPathComponent
        let parts = id.split(separator: "_").map(String.init)
        guard parts.count == 3 else { return nil }
        let created = CameraManager.stampFormatter.date(from: parts[1]).map { ISO8601DateFormatter().string(from: $0) } ?? ""
        let info = Bundle.main.infoDictionary ?? [:]
        var sys = utsname()
        uname(&sys)
        let device = withUnsafeBytes(of: &sys.machine) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
        let manifest: [String: Any] = [
            "format": 1,
            "capture_id": id,
            "subject": parts[0],
            "mode": parts[2],
            "created_utc": created,
            "views": views,
            "depth_frames_merged": framesMerged,
            "app": ["version": info["CFBundleShortVersionString"] as? String ?? "?",
                    "build": info["CFBundleVersion"] as? String ?? "?"],
            "device": device,
            "labels": "unchecked"
        ]
        let url = dir.appendingPathComponent("capture.json")
        do {
            try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys]).write(to: url)
            return url
        } catch {
            return nil
        }
    }

    // Single frame
    func saveFrame() {
        let dir = newSessionDir(mode: "photo")
        queue.async {
            do {
                let result = try self.writeFrame(prefix: "", dir: dir)
                let manifest = self.writeManifest(dir: dir, views: ["single"], framesMerged: 1)
                let zip = self.zipFolder(dir)             // one file to AirDrop: <capture_id>.zip
                DispatchQueue.main.async {
                    self.saveMessage = "\(result.report)\nSaved \(dir.lastPathComponent)"
                    self.savedFiles = zip.map { [$0] } ?? result.files + [manifest].compactMap { $0 }
                }
            } catch {
                DispatchQueue.main.async { self.saveMessage = "Save failed: \(error.localizedDescription)" }
            }
        }
    }

    // MARK: - Guided capture: one pose at a time, paced by the person, with a review after every shot
    //
    // front -> left -> right (then, on the summary, any extra pose that would cover what is missing). For each pose:
    //   positioning  the live view is judged against the pose (face in frame, distance, turn, lips together). When all of
    //                it holds for a second the shot is taken by itself; "Capture now" takes it at once; auto can be turned off.
    //   capturing    the 16-frame depth burst, about 0.6 s
    //   reviewing    the verdict. A clean shot is kept after 1.8 s; a poor one waits for Keep or Retake. The camera keeps
    //                running behind the card: nothing modal.
    //   summary      after the last pose: every pose with its verdict, Retake on any, Add pose for what is missing, 3D look,
    //                and Finish (writes capture.json and the zip). Nothing is zipped before Finish, so retakes cost nothing.

    func startGuidedCapture() {
        guard stage == .idle, !isRecording else { return }
        savedFiles = []
        saveMessage = ""
        coverage = [:]
        review = []
        clouds = [:]
        let dir = newSessionDir(mode: burstCount > 1 ? "burst" : "guided")
        lastSessionDir = dir
        sessionPoses = ["front", "left", "right"]
        returnToSummary = false
        stage = .positioning("front")
    }

    /// Take the shot now, without waiting for the hold.
    func captureNow() {
        guard case .positioning(let pose) = stage else { return }
        beginBurst(pose)
    }

    /// Accept the pose just shot and go on (to the next pose, or back to the summary after a retake or an added pose).
    func keepPose() {
        guard case .reviewing(let pose) = stage else { return }
        keepWork?.cancel()
        autoKeepIn = nil
        if returnToSummary {
            returnToSummary = false
            stage = .summary
        } else if let i = sessionPoses.firstIndex(of: pose), i + 1 < sessionPoses.count {
            stage = .positioning(sessionPoses[i + 1])
        } else {
            stage = .summary
        }
    }

    /// The person is looking at the pose (the 3D sheet): do not keep it on a timer any more; Keep or Retake decides.
    func holdReview() {
        keepWork?.cancel()
        autoKeepIn = nil
    }

    /// Shoot the pose being reviewed again (its files are overwritten).
    func retakeCurrent() {
        guard case .reviewing(let pose) = stage else { return }
        keepWork?.cancel()
        autoKeepIn = nil
        stage = .positioning(pose)
    }

    /// From the summary: shoot a pose again.
    func retakePose(_ name: String) {
        guard stage == .summary else { return }
        returnToSummary = true
        stage = .positioning(name)
    }

    /// From the summary: add a pose (up = under the jaw, down = forehead) to cover what is missing.
    func addPose(_ name: String) {
        guard stage == .summary else { return }
        if !sessionPoses.contains(name) { sessionPoses.append(name) }
        returnToSummary = true
        stage = .positioning(name)
    }

    /// Write capture.json and the zip, and leave the session. The review and coverage stay on screen.
    func finishSession() {
        guard stage == .summary, let dir = lastSessionDir else { return }
        let views = sessionPoses.filter { p in review.contains { $0.pose == p } }
        saveMessage = "Saving..."
        queue.async {
            let manifest = self.writeManifest(dir: dir, views: views, framesMerged: self.burstCount)
            let zip = self.zipFolder(dir)
            DispatchQueue.main.async {
                if let zip = zip {
                    self.savedFiles = [zip]
                } else if let manifest = manifest {
                    self.savedFiles.append(manifest)
                }
                self.saveMessage = "Saved \(dir.lastPathComponent)" + (zip != nil ? ".zip" : "")
                self.stage = .idle
            }
        }
    }

    /// Leave without saving a zip (the folder with the poses so far stays on the phone).
    func cancelSession() {
        keepWork?.cancel()
        autoKeepIn = nil
        saveMessage = "Session cancelled"
        stage = .idle
    }

    private func beginBurst(_ pose: String) {
        guard let dir = lastSessionDir else { return }
        readySince = nil
        holdProgress = 0
        stage = .capturing(pose)
        capturePose(pose, in: dir)                     // starts collecting the depth burst now
    }

    // Main thread: what the prompt, the pose and the hold show for the new stage.
    private func stageChanged() {
        switch stage {
        case .positioning(let pose): prompt = CameraManager.poseText[pose] ?? pose
        case .capturing: prompt = "Hold still..."
        default: prompt = ""
        }
        if case .positioning = stage {} else { readySince = nil; holdProgress = 0 }
    }

    // Main thread, from the live view: the readiness for the pose being asked for, and the hold that triggers the shot.
    private func updateReadiness(_ ready: Bool, _ hint: String) {
        isReady = ready
        readyHint = hint
        guard case .positioning(let pose) = stage else { return }
        guard ready else { readySince = nil; holdProgress = 0; return }
        if readySince == nil {
            readySince = Date()
            UIImpactFeedbackGenerator(style: .light).impactOccurred()
        }
        let held = Date().timeIntervalSince(readySince ?? Date())
        holdProgress = min(1.0, held / CameraManager.holdSeconds)
        if autoCapture && held >= CameraManager.holdSeconds { beginBurst(pose) }
    }

    // Main thread, after a pose's files are written: show the verdict; a clean shot is kept on its own.
    private func afterPose(_ name: String) {
        if !review.contains(where: { $0.pose == name }) {
            review.append(PoseReview(pose: name, ok: false, verdict: "No face found: retake"))
        }
        let ok = review.first(where: { $0.pose == name })?.ok ?? false
        stage = .reviewing(name)
        UIImpactFeedbackGenerator(style: ok ? .light : .heavy).impactOccurred()
        keepWork?.cancel()
        guard ok else { autoKeepIn = nil; return }
        autoKeepIn = CameraManager.autoKeepSeconds
        let work = DispatchWorkItem { [weak self] in self?.keepPose() }
        keepWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + CameraManager.autoKeepSeconds, execute: work)
    }

    // On the main thread: fold one pose's QA into the session's coverage, review lines and 3D clouds.
    private func recordPose(_ pose: String, qa: PoseQA, cloud: [SIMD3<Float>], landmarks: [SIMD3<Float>?]) {
        for (region, share) in qa.regionShare { coverage[region] = max(coverage[region] ?? 0, Float(share)) }
        review.removeAll { $0.pose == pose }
        review.append(PoseReview(pose: pose, ok: qa.ok, verdict: qa.verdict))
        clouds[pose] = CloudPreviewData(pose: pose, points: cloud, landmarks: landmarks)
    }

    // Collect a burst of depth frames, then save the pose with their per-pixel median.
    private func capturePose(_ name: String, in dir: URL) {
        queue.async {
            self.burstFrames = []
            self.burstLandmarks = []
            self.currentBurstPose = name
            self.burstPixelBuffer = nil
            self.burstDone = { frames, pb in
                DispatchQueue.global(qos: .userInitiated).async {
                    let merged = self.medianDepth(frames)
                    self.queue.async { self.finishPose(name, in: dir, depth: merged, frames: frames.count, pixels: pb) }
                }
            }
            self.burstTarget = self.burstCount
            // if frames stop arriving, use what we have
            self.queue.asyncAfter(deadline: .now() + 2.5) { self.finishBurst() }
        }
    }

    // Call only on `queue`.
    private func finishBurst() {
        guard burstTarget > 0 else { return }
        let frames = burstFrames
        let pb = burstPixelBuffer
        let done = burstDone
        if let n = currentBurstPose { burstLandmarksByPose[n] = burstLandmarks }
        burstLandmarks = []
        burstTarget = 0
        burstFrames = []
        burstPixelBuffer = nil
        burstDone = nil
        done?(frames, pb)
    }

    // Per-pixel median of the valid readings (meters). A pixel needs readings in at least half the
    // frames, otherwise it stays 0 (no depth). The median also drops single-frame flying pixels.
    private func medianDepth(_ frames: [[Float]]) -> [Float]? {
        guard let first = frames.first else { return nil }
        if frames.count == 1 { return first }
        let n = first.count
        let need = max(2, frames.count / 2)
        var out = [Float](repeating: 0, count: n)
        var vals = [Float]()
        vals.reserveCapacity(frames.count)
        for i in 0..<n {
            vals.removeAll(keepingCapacity: true)
            for f in frames where f.count == n {
                let v = f[i]
                if v.isFinite && v > 0 { vals.append(v) }
            }
            if vals.count >= need {
                vals.sort()
                out[i] = vals[vals.count / 2]
            }
        }
        return out
    }

    // Call only on `queue`. Writes one pose; the review (and the keep or retake) happens on the main thread.
    private func finishPose(_ name: String, in dir: URL, depth: [Float]?, frames: Int, pixels: CVPixelBuffer?) {
        let outcome: (files: [URL], line: String)
        do {
            let r = try self.writeFrame(prefix: "\(name)_", dir: dir, depthOverride: depth, burstFrames: frames, pixelOverride: pixels,
                                        burstLandmarks2D: self.burstLandmarksByPose[name])
            outcome = (r.files, "\(name): \(r.report)" + (frames > 1 ? " | \(frames) depth frames merged" : ""))
        } catch {
            outcome = ([], "\(name) failed: \(error.localizedDescription)")
        }
        // writeFrame queued the pose's QA on the main thread already, so the review line is there when this runs
        DispatchQueue.main.async {
            self.saveMessage = outcome.line
            self.afterPose(name)
        }
    }

    // MARK: - Live vision: face mesh, status label, recording. Runs on `visionQueue`.

    private func processVision(depth: AVDepthData, pixelBuffer pb: CVPixelBuffer, time: Double) {
        let ms = Int(time * 1000)
        guard ms > lastTimestampMs, let vl = videoLandmarker,
              let small = uprightBuffer(from: pb, maxSide: 640) else { return }
        lastTimestampMs = ms

        var lms: [NormalizedLandmark] = []
        var bs: (names: [String], scores: [Float])?
        if let image = try? MPImage(pixelBuffer: small),
           let result = try? vl.detect(videoFrame: image, timestampInMilliseconds: ms),
           let first = result.faceLandmarks.first {
            lms = first
            bs = blendshapes(result)
        }
        if !lms.isEmpty {
            let frame2D: [[Float]] = lms.map { [$0.x, $0.y] }
            queue.async { if self.burstTarget > 0 { self.burstLandmarks.append(frame2D) } }
        }
        // The live views are shown as a mirror (selfie) image, so the overlay is mirrored too
        let norm = lms.map { CGPoint(x: 1 - CGFloat($0.x), y: CGFloat($0.y)) }

        // 3D positions in mm, and how many landmarks have a valid depth reading
        var pts: [SIMD3<Float>?] = []
        var withDepth = 0
        var inFrame = true
        var valid: [Bool] = []
        var kUsed: Intrinsics?
        var depthArr: [Float] = []
        var dW = 0, dH = 0
        if !lms.isEmpty {
            let (arr, w, h) = depthArray(depth.depthDataMap)
            depthArr = arr; dW = w; dH = h
            kUsed = scaledIntrinsics(depth.cameraCalibrationData, depthWidth: w)
            for lm in lms {
                let inside = lm.x >= 0 && lm.x <= 1 && lm.y >= 0 && lm.y <= 1
                if !inside { inFrame = false }
                let u = lm.y * Float(w), v = (1 - lm.x) * Float(h)
                if inside, let k = kUsed, let z = sampleDepth(arr, w, h, u, v) {
                    pts.append(SIMD3<Float>((u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z) * 1000)
                    withDepth += 1
                    valid.append(true)
                } else {
                    pts.append(nil)
                    valid.append(false)
                }
            }
        }

        var recCount = 0
        if recording {
            if lms.isEmpty {
                recMisses += 1
                // Turned past where the face tracker works (ears, side of the head): with RAW on,
                // keep the colour + depth frame anyway (no landmarks), for the 3D head build.
                if recRaw, let dir = recDir, !recFrames.isEmpty {
                    rawSeen += 1
                    if rawSeen % rawEvery == 0 {
                        let (arr, w, h) = depthArray(depth.depthDataMap)
                        let rawIndex = queueRawFrame(dir: dir.appendingPathComponent("raw"),
                                                     depth: arr, w: w, h: h, pb: pb)
                        recFrames.append((time - recStart, [], [], rawIndex))
                    }
                }
            } else {
                if recFrames.isEmpty {
                    recStart = time
                    recIntrinsics = kUsed
                    var m: [String: Any] = [
                        "depth_width": dW, "depth_height": dH,
                        "rgb_width": CVPixelBufferGetWidth(pb), "rgb_height": CVPixelBufferGetHeight(pb),
                        "depth_filtered": depth.isDepthDataFiltered
                    ]
                    if let cal = depth.cameraCalibrationData {
                        let im = cal.intrinsicMatrix
                        let d = cal.intrinsicMatrixReferenceDimensions
                        m["fx"] = Double(im.columns.0.x); m["fy"] = Double(im.columns.1.y)
                        m["cx"] = Double(im.columns.2.x); m["cy"] = Double(im.columns.2.y)
                        m["intrinsics_ref_width"] = Double(d.width)
                        m["intrinsics_ref_height"] = Double(d.height)
                        m.merge(lensMeta(cal)) { a, _ in a }
                    }
                    recMeta = m
                }
                if recBlendNames.isEmpty, let b = bs { recBlendNames = b.names }
                var rawIndex: Int?
                if recRaw, let dir = recDir {
                    rawSeen += 1
                    if rawSeen % rawEvery == 0 {
                        rawIndex = queueRawFrame(dir: dir.appendingPathComponent("raw"),
                                                 depth: depthArr, w: dW, h: dH, pb: pb)
                    }
                }
                recFrames.append((time - recStart, pts, bs?.scores ?? [], rawIndex))
            }
            recCount = recFrames.count
        }

        let label: String
        let ok: Bool
        if lms.isEmpty {
            label = "NO FACE"; ok = false
        } else if !inFrame {
            label = "\(withDepth)/\(lms.count) · FACE CUT OFF"; ok = false
        } else {
            label = "\(withDepth)/\(lms.count)"; ok = (withDepth == lms.count)
        }

        var photo: UIImage?
        if wantRGB {
            let ci = CIImage(cvPixelBuffer: small)
            // Shown mirrored (selfie view), like the depth view and the overlay
            if let cg = ciContext.createCGImage(ci, from: ci.extent) {
                photo = UIImage(cgImage: cg, scale: 1, orientation: .upMirrored)
            }
        }
        let misses = recMisses
        let isRec = recording
        let noseZ: Float? = pts.count > 1 ? pts[1]?.z : nil
        let readiness = CaptureQA.readiness(pose: poseForReady, points: pts, inFrame: inFrame, withDepth: withDepth)
        DispatchQueue.main.async {
            self.distanceMM = noseZ
            self.updateReadiness(readiness.ready, readiness.hint)
            self.meshPoints = norm
            self.meshValid = valid
            self.faceStatus = label
            self.faceOK = ok
            if let photo = photo { self.rgbImage = photo }
            if isRec && recCount % 10 == 0 {
                self.saveMessage = "Recording: \(recCount) frames, \(misses) without a face"
            }
        }
    }

    // Saves one raw RGB + depth frame in the background. Returns its index, or nil if skipped (writer busy).
    // Call only on `visionQueue`.
    private func queueRawFrame(dir: URL, depth: [Float], w: Int, h: Int, pb: CVPixelBuffer) -> Int? {
        if rawPending >= 3 { rawDropped += 1; return nil }
        rawPending += 1
        let index = rawSaved
        rawSaved += 1
        rawQueue.async {
            let name = String(format: "frame_%05d", index)
            autoreleasepool {
                let ci = CIImage(cvPixelBuffer: pb)
                if let cg = self.rawCI.createCGImage(ci, from: ci.extent),
                   let jpg = UIImage(cgImage: cg).jpegData(compressionQuality: 0.9) {
                    try? jpg.write(to: dir.appendingPathComponent("\(name)_rgb.jpg"))
                }
            }
            if index % 30 == 0 {
                print(String(format: "[rec] raw frame %d, app memory left %.0f MB", index,
                             Double(os_proc_available_memory()) / 1e6))
            }
            let data = depth.withUnsafeBufferPointer { Data(buffer: $0) }
            try? data.write(to: dir.appendingPathComponent("\(name)_depth_\(w)x\(h)_float32_m.bin"))
            self.visionQueue.async { self.rawPending -= 1 }
        }
        return index
    }

    // Zips a folder (so hundreds of raw frames can be shared as one file)
    private func zipFolder(_ dir: URL) -> URL? {
        var result: URL?
        var error: NSError?
        NSFileCoordinator().coordinate(readingItemAt: dir, options: [.forUploading], error: &error) { zipped in
            let dest = dir.deletingLastPathComponent().appendingPathComponent(dir.lastPathComponent + ".zip")
            try? FileManager.default.removeItem(at: dest)
            if (try? FileManager.default.copyItem(at: zipped, to: dest)) != nil { result = dest }
        }
        return result
    }

    func startRecording() {
        guard !isRecording, !isCapturing else { return }
        isRecording = true
        saveMessage = "Recording... start with a neutral face"
        savedFiles = []
        let dir = newSessionDir(mode: "record")          // named on the main thread, where subjectID is set
        visionQueue.async {
            self.recFrames = []
            self.recMisses = 0
            self.recBlendNames = []
            self.recMeta = [:]
            self.rawSeen = 0; self.rawSaved = 0; self.rawDropped = 0; self.rawPending = 0
            self.recRaw = self.wantRaw
            self.recDir = dir
            let rawDir = dir.appendingPathComponent("raw")
            try? FileManager.default.createDirectory(at: self.recRaw ? rawDir : dir, withIntermediateDirectories: true)
            self.recording = true
        }
    }

    func stopRecording() {
        guard isRecording else { return }
        visionQueue.async {
            self.recording = false
            self.rawQueue.sync { }                 // wait until every queued raw frame is written
            let frames = self.recFrames, misses = self.recMisses, k = self.recIntrinsics
            let dir = self.recDir ?? self.newSessionDir(mode: "record")
            let usedRaw = self.recRaw
            let savedRaw = self.rawSaved, droppedRaw = self.rawDropped
            var message: String
            var files: [URL] = []
            do {
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                func r2(_ v: Float) -> Double { (Double(v) * 100).rounded() / 100 }
                let frameJSON: [Any] = frames.map { f in
                    let pts: [Any] = f.pts.map { p -> Any in
                        if let p = p { return [r2(p.x), r2(p.y), r2(p.z)] }
                        return NSNull()
                    }
                    var entry: [String: Any] = ["t": (f.t * 1000).rounded() / 1000, "pts": pts]
                    if !f.bs.isEmpty { entry["bs"] = f.bs.map { (Double($0) * 1000).rounded() / 1000 } }
                    if let r = f.raw { entry["raw"] = r }
                    return entry
                }
                var root: [String: Any] = ["units": "mm", "frame_count": frames.count,
                                           "frames_without_face": misses, "frames": frameJSON]
                if !self.recBlendNames.isEmpty { root["blendshape_names"] = self.recBlendNames }
                if let k = k {
                    root["fx"] = Double(k.fx); root["fy"] = Double(k.fy)
                    root["cx"] = Double(k.cx); root["cy"] = Double(k.cy)
                }
                let url = dir.appendingPathComponent("landmarks_sequence_mm.json")
                try JSONSerialization.data(withJSONObject: root, options: []).write(to: url)
                files = [url]

                // camera numbers, lens distortion and pupil distance (depth-scale check)
                var meta = self.recMeta
                meta["raw_frames_saved"] = savedRaw
                meta["raw_frames_dropped"] = droppedRaw
                meta["raw_every_nth_frame"] = self.rawEvery
                let noseZs = frames.compactMap { $0.pts.count > 1 ? $0.pts[1]?.z : nil }.sorted()
                if !noseZs.isEmpty { meta["distance_mm_median"] = Double(noseZs[noseZs.count / 2]) }
                meta["frames_with_face"] = frames.filter { !$0.pts.isEmpty }.count
                let ipds = frames.compactMap { self.pupilDistance($0.pts) }
                let irisIPDs = ipds.filter { $0.source == "iris" }.map { $0.mm }.sorted()
                let anyIPDs = ipds.map { $0.mm }.sorted()
                var pupilNote = ""
                if !irisIPDs.isEmpty {
                    meta["pupil_distance_mm_median"] = Double(irisIPDs[irisIPDs.count / 2])
                    meta["pupil_source"] = "iris"
                    pupilNote = String(format: " | pupils %.1f mm", irisIPDs[irisIPDs.count / 2])
                } else if !anyIPDs.isEmpty {
                    meta["pupil_distance_mm_median"] = Double(anyIPDs[anyIPDs.count / 2])
                    meta["pupil_source"] = "eye corners (approx)"
                    pupilNote = String(format: " | pupils ~%.1f mm", anyIPDs[anyIPDs.count / 2])
                }
                let metaURL = dir.appendingPathComponent("recording_meta.json")
                try JSONSerialization.data(withJSONObject: meta, options: .prettyPrinted).write(to: metaURL)
                files.append(metaURL)

                if let manifest = self.writeManifest(dir: dir, views: [], framesMerged: 1) {
                    files.append(manifest)
                }
                // One file to AirDrop: <capture_id>.zip (individual files only if zipping fails).
                if let zip = self.zipFolder(dir) { files = [zip] }
                var rawNote = ""
                if usedRaw {
                    rawNote = "\nRaw frames: \(savedRaw) saved, \(droppedRaw) skipped (writer busy)"
                }
                let secs = frames.last?.t ?? 0
                message = String(format: "Saved %d frames over %.1f s (%.0f fps), %d without a face%@%@\n%@",
                                 frames.count, secs, secs > 0 ? Double(frames.count) / secs : 0,
                                 misses, pupilNote, rawNote, dir.lastPathComponent)
            } catch {
                message = "Save failed: \(error.localizedDescription)"
            }
            DispatchQueue.main.async {
                self.isRecording = false
                self.saveMessage = message
                self.savedFiles = files
            }
        }
    }
}
