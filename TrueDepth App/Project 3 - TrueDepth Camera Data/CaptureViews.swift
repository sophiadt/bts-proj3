import SceneKit
import SwiftUI

// UNTESTED: written without Xcode or a Mac, so none of this has been compiled or run. See docs/app_capture_ux.md.
//
// The operator's side of capture quality: a distance meter with a target band, a face guide and a ghost head for the
// pose being asked for, a coverage strip that fills as regions are covered, a review card after a session (with the pose
// that would fix what is missing, and Retake), and a 3D look at what was captured.

// MARK: - Distance meter

struct DistanceBand: View {
    let distanceMM: Float?
    private let shown: ClosedRange<Double> = 200...480

    var body: some View {
        let band = CaptureQA.distanceBandMM
        let inBand = distanceMM.map { band.contains(Double($0)) } ?? false
        GeometryReader { geo in
            let w = geo.size.width
            func x(_ mm: Double) -> CGFloat {
                CGFloat((min(max(mm, shown.lowerBound), shown.upperBound) - shown.lowerBound) / (shown.upperBound - shown.lowerBound)) * w
            }
            ZStack(alignment: .leading) {
                Capsule().fill(Color.white.opacity(0.15))
                Capsule().fill(Color.green.opacity(0.45))
                    .frame(width: x(band.upperBound) - x(band.lowerBound))
                    .offset(x: x(band.lowerBound))
                if let d = distanceMM {
                    Circle().fill(inBand ? Color.green : Color.orange)
                        .frame(width: 14, height: 14)
                        .offset(x: x(Double(d)) - 7)
                }
            }
        }
        .frame(height: 14)
        .overlay(alignment: .trailing) {
            Text(distanceMM.map { String(format: "%.0f mm", $0) } ?? "no face")
                .font(.system(size: 10, design: .monospaced))
                .foregroundColor(Color.white.opacity(0.7))
                .offset(y: 14)
        }
        .padding(.horizontal, 30)
        .accessibilityLabel("Distance to the face")
    }
}

// MARK: - Face guide and the ghost head for the requested pose

struct GhostHead: View {
    let pose: String           // "front", "left", "right", or "" for the plain guide
    let active: Bool

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width, h = geo.size.height
            let turn: CGFloat = pose == "left" ? -1 : (pose == "right" ? 1 : 0)   // toward the subject's side
            ZStack {
                Ellipse()
                    .stroke(Color.white.opacity(active ? 0.85 : 0.35),
                            style: StrokeStyle(lineWidth: 2, dash: active ? [8, 6] : []))
                    .frame(width: w * (turn == 0 ? 0.52 : 0.44), height: h * 0.66)
                    .offset(x: turn * w * 0.03)
                if active {
                    // nose tick: where the nose should sit for this pose
                    Capsule().fill(Color.white.opacity(0.85))
                        .frame(width: 3, height: h * 0.07)
                        .offset(x: turn * w * 0.09, y: h * 0.02)
                }
            }
            .frame(width: w, height: h)
        }
        .allowsHitTesting(false)
    }
}

// MARK: - Coverage strip

struct CoverageStrip: View {
    let coverage: [String: Float]

    var body: some View {
        let regions = CaptureQA.allRegions
        LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 4), count: 5), spacing: 4) {
            ForEach(regions, id: \.self) { name in
                let share = coverage[name] ?? 0
                let covered = Double(share) >= CaptureQA.minimumShare
                Text(name)
                    .font(.system(size: 10, weight: .semibold))
                    .lineLimit(1)
                    .minimumScaleFactor(0.7)
                    .foregroundColor(covered ? Color.black : Color.white.opacity(0.7))
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 4)
                    .background(covered ? Color.green : (share > 0 ? Color.orange.opacity(0.6) : Color.white.opacity(0.12)),
                                in: Capsule())
            }
        }
        .padding(.horizontal, 24)
        .accessibilityLabel("Coverage so far")
    }
}

// MARK: - Review card (after a session)

struct ReviewCard: View {
    let review: [PoseReview]
    let coverage: [String: Float]
    var retake: ((String) -> Void)? = nil          // nil = read-only (after Finish)
    var addPose: ((String) -> Void)? = nil
    var finish: (() -> Void)? = nil
    let showCloud: (String) -> Void

    var body: some View {
        let missing = CaptureQA.allRegions.filter { Double(coverage[$0] ?? 0) < CaptureQA.minimumShare }
        let taken = Set(review.map { $0.pose })
        VStack(alignment: .leading, spacing: 8) {
            ForEach(review) { r in
                HStack(spacing: 8) {
                    Image(systemName: r.ok ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                        .foregroundColor(r.ok ? .green : .orange)
                    Text(CameraManager.poseTitle[r.pose] ?? r.pose.capitalized)
                        .font(.system(size: 13, weight: .semibold)).foregroundColor(.white)
                    Text(r.verdict).font(.system(size: 12)).foregroundColor(Color.white.opacity(0.75)).lineLimit(2)
                    Spacer()
                    if let retake = retake {
                        if r.ok {
                            Button("Retake") { retake(r.pose) }
                                .font(.system(size: 12, weight: .semibold))
                                .buttonStyle(.bordered)
                        } else {
                            Button("Retake") { retake(r.pose) }
                                .font(.system(size: 12, weight: .semibold))
                                .buttonStyle(.borderedProminent)
                        }
                    }
                }
            }
            Text(CaptureQA.advice(missing: missing))
                .font(.system(size: 12))
                .foregroundColor(missing.isEmpty ? Color.green : Color.yellow)
            if let addPose = addPose, !missing.isEmpty {
                HStack(spacing: 8) {
                    ForEach(["up", "down"].filter { !taken.contains($0) }, id: \.self) { name in
                        Button("Add: \(CameraManager.poseTitle[name] ?? name)") { addPose(name) }
                            .font(.system(size: 12, weight: .semibold))
                            .buttonStyle(.bordered)
                    }
                }
            }
            HStack {
                Button { showCloud(review.first?.pose ?? "front") } label: {
                    Label("Look at it in 3D", systemImage: "cube.transparent")
                        .font(.system(size: 13, weight: .semibold))
                }
                Spacer()
                if let finish = finish {
                    Button("Finish and save") { finish() }
                        .font(.system(size: 14, weight: .bold))
                        .buttonStyle(.borderedProminent)
                }
            }
        }
        .padding(12)
        .background(Color.white.opacity(0.10), in: RoundedRectangle(cornerRadius: 14))
        .padding(.horizontal, 20)
    }
}

// MARK: - The guided session's panel: what to do now, for each stage (UNTESTED, written without Xcode)

struct SessionPanel: View {
    @ObservedObject var camera: CameraManager
    let showCloud: (String) -> Void

    var body: some View {
        switch camera.stage {
        case .idle:
            if !camera.review.isEmpty {
                ReviewCard(review: camera.review, coverage: camera.coverage, showCloud: showCloud).padding(.top, 8)
            }
        case .positioning(let pose):
            positioning(pose).padding(.top, 8)
        case .capturing:
            card {
                HStack(spacing: 10) {
                    ProgressView().tint(.white)
                    Text("Hold still...").font(.system(size: 15, weight: .semibold)).foregroundColor(.white)
                }
            }.padding(.top, 8)
        case .reviewing(let pose):
            reviewing(pose).padding(.top, 8)
        case .summary:
            ReviewCard(review: camera.review, coverage: camera.coverage,
                       retake: { camera.retakePose($0) }, addPose: { camera.addPose($0) },
                       finish: { camera.finishSession() }, showCloud: showCloud)
                .padding(.top, 8)
        }
    }

    private func card<C: View>(@ViewBuilder _ content: () -> C) -> some View {
        VStack(alignment: .leading, spacing: 8) { content() }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.white.opacity(0.10), in: RoundedRectangle(cornerRadius: 14))
            .padding(.horizontal, 20)
    }

    private func positioning(_ pose: String) -> some View {
        let n = camera.sessionPoses.firstIndex(of: pose).map { $0 + 1 } ?? 1
        return card {
            HStack {
                Text("\(CameraManager.poseTitle[pose] ?? pose), \(n) of \(camera.sessionPoses.count)")
                    .font(.system(size: 14, weight: .bold)).foregroundColor(.white)
                Spacer()
                Button("Cancel") { camera.cancelSession() }
                    .font(.system(size: 12)).foregroundColor(Color.white.opacity(0.7))
            }
            HStack(spacing: 6) {
                Image(systemName: camera.isReady ? "checkmark.circle.fill" : "arrow.triangle.2.circlepath")
                    .foregroundColor(camera.isReady ? .green : .yellow)
                Text(camera.readyHint.isEmpty ? "Looking for your face..." : camera.readyHint)
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundColor(camera.isReady ? .green : .yellow)
            }
            if camera.autoCapture {
                ProgressView(value: camera.holdProgress).tint(.green)
            }
            HStack {
                Toggle("Shoot by itself", isOn: $camera.autoCapture)
                    .font(.system(size: 12)).foregroundColor(Color.white.opacity(0.8))
                    .toggleStyle(.switch)
                Button("Capture now") { camera.captureNow() }
                    .font(.system(size: 13, weight: .semibold))
                    .buttonStyle(.borderedProminent)
            }
        }
    }

    private func reviewing(_ pose: String) -> some View {
        let r = camera.review.first { $0.pose == pose }
        let ok = r?.ok ?? false
        return card {
            HStack(spacing: 8) {
                Image(systemName: ok ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                    .foregroundColor(ok ? .green : .orange)
                Text(CameraManager.poseTitle[pose] ?? pose).font(.system(size: 14, weight: .bold)).foregroundColor(.white)
                Spacer()
            }
            Text(r?.verdict ?? "").font(.system(size: 13)).foregroundColor(Color.white.opacity(0.85))
            Button { camera.holdReview(); showCloud(pose) } label: {
                Label("Look at it in 3D", systemImage: "cube.transparent")
                    .font(.system(size: 13, weight: .semibold))
            }
            HStack {
                if ok {
                    Button("Retake") { camera.retakeCurrent() }
                        .font(.system(size: 13, weight: .semibold))
                        .buttonStyle(.bordered)
                } else {
                    Button("Retake") { camera.retakeCurrent() }
                        .font(.system(size: 13, weight: .semibold))
                        .buttonStyle(.borderedProminent)
                }
                Spacer()
                if camera.autoKeepIn != nil { Text("Keeping it...").font(.system(size: 12)).foregroundColor(Color.white.opacity(0.6)) }
                Button("Keep") { camera.keepPose() }
                    .font(.system(size: 13, weight: .semibold))
                    .buttonStyle(.borderedProminent)
            }
        }
    }
}

// MARK: - 3D look at the capture (not the fit: the fit runs in the pipeline, not on the phone)

struct CloudPreviewScreen: View {
    let clouds: [String: CloudPreviewData]
    let edges: [(Int, Int)]
    @State private var pose: String
    @State private var mode = 2                 // 0 points, 1 wireframe, 2 both
    @Environment(\.dismiss) private var dismiss

    init(clouds: [String: CloudPreviewData], edges: [(Int, Int)], pose: String = "front") {
        self.clouds = clouds
        self.edges = edges
        _pose = State(initialValue: pose)
    }

    var body: some View {
        VStack(spacing: 8) {
            HStack {
                Picker("Pose", selection: $pose) {
                    ForEach(clouds.keys.sorted(), id: \.self) { Text($0.capitalized).tag($0) }
                }.pickerStyle(.segmented)
                Button("Done") { dismiss() }
            }
            .padding(.horizontal, 12)
            Picker("Show", selection: $mode) {
                Text("Points").tag(0); Text("Wireframe").tag(1); Text("Both").tag(2)
            }.pickerStyle(.segmented).padding(.horizontal, 12)
            if let data = clouds[pose] ?? clouds.values.first {
                CloudPreview(data: data, edges: edges, showPoints: mode != 1, showWire: mode != 0)
                    .id(data.pose)
            } else {
                Spacer(); Text("Nothing captured yet").foregroundColor(.gray); Spacer()
            }
            Text("The measured depth and MediaPipe's mesh, as the pipeline will receive them. Drag to orbit, pinch to zoom, double-tap to reset.")
                .font(.system(size: 11)).foregroundColor(Color.white.opacity(0.6)).padding(.horizontal, 16).padding(.bottom, 8)
        }
        .background(Color.black.ignoresSafeArea())
        .onAppear { if clouds[pose] == nil, let first = clouds.keys.sorted().first { pose = first } }
    }
}

struct CloudPreview: UIViewRepresentable {
    let data: CloudPreviewData
    let edges: [(Int, Int)]
    let showPoints: Bool
    let showWire: Bool

    // camera frame (x along the sensor's long side, y down, z away) -> an upright view of the face from the front:
    // scene X = -y, Y = -x, Z = zc - z, in metres, centred on the nose
    private func scenePoint(_ p: SIMD3<Float>, centre c: SIMD3<Float>) -> SCNVector3 {
        SCNVector3(-(p.y - c.y) / 1000, -(p.x - c.x) / 1000, (c.z - p.z) / 1000)
    }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.backgroundColor = .black
        view.allowsCameraControl = true            // orbit, pinch to zoom, double-tap to reset
        view.scene = SCNScene()
        let cam = SCNNode()
        cam.camera = SCNCamera()
        cam.camera?.zNear = 0.01
        cam.position = SCNVector3(0, 0, 0.45)
        view.scene?.rootNode.addChildNode(cam)
        view.pointOfView = cam
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        guard let root = view.scene?.rootNode else { return }
        root.childNode(withName: "points", recursively: false)?.removeFromParentNode()
        root.childNode(withName: "wire", recursively: false)?.removeFromParentNode()
        let centre = data.landmarks.count > 1 ? (data.landmarks[1] ?? SIMD3<Float>(0, 0, 350)) : SIMD3<Float>(0, 0, 350)

        let pts = data.points.map { scenePoint($0, centre: centre) }
        if !pts.isEmpty {
            let idx = (0..<pts.count).map { Int32($0) }
            let el = SCNGeometryElement(data: Data(bytes: idx, count: idx.count * MemoryLayout<Int32>.size),
                                        primitiveType: .point, primitiveCount: pts.count,
                                        bytesPerIndex: MemoryLayout<Int32>.size)
            el.pointSize = 2
            el.minimumPointScreenSpaceRadius = 1
            el.maximumPointScreenSpaceRadius = 3
            let g = SCNGeometry(sources: [SCNGeometrySource(vertices: pts)], elements: [el])
            let m = SCNMaterial(); m.diffuse.contents = UIColor.white; m.lightingModel = .constant
            g.materials = [m]
            let node = SCNNode(geometry: g)
            node.name = "points"
            node.isHidden = !showPoints
            root.addChildNode(node)
        }

        var verts: [SCNVector3] = []
        var index: [Int: Int32] = [:]
        var lines: [Int32] = []
        func slot(_ i: Int) -> Int32? {
            guard i < data.landmarks.count, let p = data.landmarks[i] else { return nil }
            if let s = index[i] { return s }
            let s = Int32(verts.count)
            verts.append(scenePoint(p, centre: centre))
            index[i] = s
            return s
        }
        for (a, b) in edges {
            if let sa = slot(a), let sb = slot(b) { lines += [sa, sb] }
        }
        if !lines.isEmpty {
            let el = SCNGeometryElement(data: Data(bytes: lines, count: lines.count * MemoryLayout<Int32>.size),
                                        primitiveType: .line, primitiveCount: lines.count / 2,
                                        bytesPerIndex: MemoryLayout<Int32>.size)
            let g = SCNGeometry(sources: [SCNGeometrySource(vertices: verts)], elements: [el])
            let m = SCNMaterial(); m.diffuse.contents = UIColor.yellow; m.lightingModel = .constant
            g.materials = [m]
            let node = SCNNode(geometry: g)
            node.name = "wire"
            node.isHidden = !showWire
            root.addChildNode(node)
        }
    }
}
