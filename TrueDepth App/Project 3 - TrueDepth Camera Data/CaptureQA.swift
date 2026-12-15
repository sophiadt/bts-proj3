import Foundation
import simd

// UNTESTED: written without Xcode or a Mac, so none of this has been compiled or run. Build it, fix what the
// compiler finds, and try it on a phone before relying on it. See docs/app_capture_ux.md.
//
// Capture quality, computed from what a pose already holds (the 478 landmarks lifted to 3D, the merged depth map),
// so it needs no registration and no merge: each pose is judged on its own. The pipeline (pipeline/capture.py,
// tools/coverage_map.py) judges the final per-vertex coverage, which does need registration across poses.

struct PoseQA {
    var validDepthFraction: Double          // share of depth pixels with a reading inside the landmarks' bounding box
    var regionShare: [String: Double]       // region -> share of valid depth in a small window there
    var landmarksWithDepth: Int
    var faceInFrame: Bool
    var distanceMM: Double?                 // nose tip depth
    var yawDeg: Double?                     // the inter-ocular axis's angle out of the image plane (signed)
    var lipGapMM: Double?
    var jawOpenScore: Double?
    var quiet: Bool                         // lips together and MediaPipe's jawOpen low: the face is at rest
    var inDistanceBand: Bool
    var ok: Bool
    var verdict: String

    var dictionary: [String: Any] {
        var d: [String: Any] = [
            "valid_depth_fraction": validDepthFraction,
            "region_share": regionShare,
            "landmarks_with_depth": landmarksWithDepth,
            "face_in_frame": faceInFrame,
            "quiet": quiet,
            "in_distance_band": inDistanceBand,
            "distance_band_mm": [CaptureQA.distanceBandMM.lowerBound, CaptureQA.distanceBandMM.upperBound],
            "ok": ok,
            "verdict": verdict
        ]
        if let v = distanceMM { d["distance_mm"] = v }
        if let v = yawDeg { d["yaw_deg"] = v }
        if let v = lipGapMM { d["lip_gap_mm"] = v }
        if let v = jawOpenScore { d["jaw_open_score"] = v }
        return d
    }
}

enum GuidedStage: Equatable {
    case idle
    case positioning(String)     // getting into the pose; the shot fires after a steady hold or on Capture now
    case capturing(String)       // the depth burst
    case reviewing(String)       // the verdict on the pose just shot
    case summary                 // every pose, retakes, extra poses, Finish

    var pose: String? {
        switch self {
        case .positioning(let p), .capturing(let p), .reviewing(let p): return p
        default: return nil
        }
    }
}

struct PoseReview: Identifiable {
    let id = UUID()
    let pose: String
    let ok: Bool
    let verdict: String
}

struct CloudPreviewData {
    let pose: String
    let points: [SIMD3<Float>]             // camera frame, mm
    let landmarks: [SIMD3<Float>?]         // 478 entries, camera frame, mm
}

enum CaptureQA {
    // The face sat 322 to 349 mm (nose) from the phone on every pose of the two s01 captures, and its median depth was
    // 350 to 368 mm. This band is set from those, not from a manual: widen it only with measured captures.
    static let distanceBandMM: ClosedRange<Double> = 300...380

    // Regions the operator sees. Landmark indices are MediaPipe's (50 and 172 are the subject's right, 280 and 397 the left).
    static let regionLandmarks: [(name: String, landmark: Int)] = [
        ("forehead", 10), ("nose", 1), ("mouth", 13), ("chin", 152),
        ("right cheek", 50), ("left cheek", 280), ("right jaw", 172), ("left jaw", 397)
    ]
    static let underJaw = "under jaw"
    static var allRegions: [String] { regionLandmarks.map { $0.name } + [underJaw] }
    static let minimumShare = 0.6              // a region counts as covered when this much of its window has depth

    /// `points`: the 478 landmarks in the camera frame (mm), nil where depth was missing. `depth`: the merged depth map in
    /// metres, row-major, `width` x `height`, with the intrinsics at that size.
    static func analyse(points: [SIMD3<Float>?], depth: [Float], width dw: Int, height dh: Int,
                        fx: Float, fy: Float, cx: Float, cy: Float,
                        blendNames: [String], blendScores: [Float]) -> PoseQA {
        func pixel(_ p: SIMD3<Float>) -> (u: Int, v: Int) {
            (Int((p.x * fx / p.z + cx).rounded()), Int((p.y * fy / p.z + cy).rounded()))
        }
        // share of window pixels with a reading (optionally also within 40 mm of a reference depth, to reject background)
        func share(u: Int, v: Int, radius r: Int, nearMM: Float? = nil) -> Double {
            guard u >= 0, u < dw, v >= 0, v < dh else { return 0 }
            var total = 0, good = 0
            for y in max(v - r, 0)...min(v + r, dh - 1) {
                for x in max(u - r, 0)...min(u + r, dw - 1) {
                    total += 1
                    let z = depth[y * dw + x]
                    guard z.isFinite, z > 0 else { continue }
                    if let ref = nearMM, abs(z * 1000 - ref) > 40 { continue }
                    good += 1
                }
            }
            return total == 0 ? 0 : Double(good) / Double(total)
        }

        let have = points.compactMap { $0 }
        var regionShare: [String: Double] = [:]
        for (name, index) in regionLandmarks {
            if index < points.count, let p = points[index] {
                let px = pixel(p)
                regionShare[name] = share(u: px.u, v: px.v, radius: 12)
            } else {
                regionShare[name] = 0
            }
        }
        // under the jaw: the depth map's columns run toward the chin (the landscape sensor lies on its side), so "below"
        // is larger u. Pixels count only if they are within 40 mm of the chin's depth (not hoodie or wall).
        if points.count > 152, let chin = points[152] {
            let px = pixel(chin)
            regionShare[underJaw] = share(u: px.u + 24, v: px.v, radius: 10, nearMM: chin.z)
        } else {
            regionShare[underJaw] = 0
        }

        var boxShare = 0.0
        if !have.isEmpty {
            let pxs = have.map { pixel($0) }
            let u0 = max(pxs.map { $0.u }.min()!, 0), u1 = min(pxs.map { $0.u }.max()!, dw - 1)
            let v0 = max(pxs.map { $0.v }.min()!, 0), v1 = min(pxs.map { $0.v }.max()!, dh - 1)
            if u1 > u0, v1 > v0 {
                var total = 0, good = 0
                for y in v0...v1 {
                    for x in u0...u1 {
                        total += 1
                        let z = depth[y * dw + x]
                        if z.isFinite && z > 0 { good += 1 }
                    }
                }
                boxShare = total == 0 ? 0 : Double(good) / Double(total)
            }
        }

        let inFrame = points.count >= 468 && points.prefix(468).allSatisfy { p in
            guard let p = p else { return false }
            let px = pixel(p)
            return px.u >= 0 && px.u < dw && px.v >= 0 && px.v < dh
        }
        let nose = points.count > 1 ? points[1] : nil
        let distance = nose.map { Double($0.z) }
        var yaw: Double?
        if points.count > 263, let a = points[33], let b = points[263] {
            let e = b - a
            yaw = Double(atan2(e.z, (e.x * e.x + e.y * e.y).squareRoot())) * 180 / .pi
        }
        var lipGap: Double?
        if points.count > 14, let a = points[13], let b = points[14] { lipGap = Double(simd_distance(a, b)) }
        var jaw: Double?
        if let i = blendNames.firstIndex(of: "jawOpen"), i < blendScores.count { jaw = Double(blendScores[i]) }
        let quiet = (lipGap ?? 99) < 3.0 && (jaw ?? 0) < 0.25
        let band = distance.map { distanceBandMM.contains($0) } ?? false

        var verdict = "Good"
        if have.count < 460 {
            verdict = inFrame ? "Face not found well: only \(have.count) of \(points.count) points have depth" : "Whole face not in frame"
        } else if !inFrame {
            verdict = "Whole face not in frame"
        } else if let d = distance, d < distanceBandMM.lowerBound {
            verdict = "Too close: move the phone back"
        } else if let d = distance, d > distanceBandMM.upperBound {
            verdict = "Too far: move the phone closer"
        } else if let worst = regionLandmarks.map({ ($0.name, regionShare[$0.name] ?? 0) }).min(by: { $0.1 < $1.1 }),
                  worst.1 < minimumShare {
            verdict = "Not enough depth on the \(worst.0)"
        } else if !quiet {
            verdict = "Face not at rest (mouth open)"
        }
        return PoseQA(validDepthFraction: boxShare, regionShare: regionShare, landmarksWithDepth: have.count,
                      faceInFrame: inFrame, distanceMM: distance, yawDeg: yaw, lipGapMM: lipGap, jawOpenScore: jaw,
                      quiet: quiet, inDistanceBand: band, ok: verdict == "Good", verdict: verdict)
    }

    /// The live view against the pose being asked for: ready, or the one thing to change. The turn is judged by its size only
    /// (front under 12 degrees, left and right over 20 and under 55): the sign of the inter-ocular angle is not trusted
    /// here, and the pipeline's mirror check judges left from right afterwards.
    static func readiness(pose: String, points: [SIMD3<Float>?], inFrame: Bool, withDepth: Int) -> (ready: Bool, hint: String) {
        guard withDepth >= 460 else { return (false, withDepth == 0 ? "No face found" : "Keep your whole face in the frame") }
        guard inFrame else { return (false, "Keep your whole face in the frame") }
        if let z = points.count > 1 ? points[1]?.z : nil {
            if Double(z) < distanceBandMM.lowerBound { return (false, "Move the phone back") }
            if Double(z) > distanceBandMM.upperBound { return (false, "Move the phone closer") }
        }
        if points.count > 263, let a = points[33], let b = points[263] {
            let e = b - a
            let yaw = abs(Double(atan2(e.z, (e.x * e.x + e.y * e.y).squareRoot())) * 180 / .pi)
            switch pose {
            case "front": if yaw > 12 { return (false, "Look straight at the phone") }
            case "left", "right":
                if yaw < 20 { return (false, "Turn your head more to your \(pose)") }
                if yaw > 55 { return (false, "Turn back a little") }
            default: if yaw > 25 { return (false, "Face the phone, only tilt your head") }
            }
        }
        if points.count > 14, let a = points[13], let b = points[14], simd_distance(a, b) > 3.0 {
            return (false, "Close your lips and relax your face")
        }
        return (true, "Ready: hold still")
    }

    /// What to do next, in plain words, for the regions no pose has covered.
    static func advice(missing: [String]) -> String {
        if missing.isEmpty { return "Every region is covered." }
        var tips: [String] = []
        if missing.contains(underJaw) { tips.append("Tilt your head back and shoot from below to see under the jaw.") }
        if missing.contains("right jaw") || missing.contains("right cheek") { tips.append("Turn your head to your right.") }
        if missing.contains("left jaw") || missing.contains("left cheek") { tips.append("Turn your head to your left.") }
        if missing.contains("forehead") { tips.append("Tilt your chin down so the forehead faces the phone.") }
        if missing.contains("nose") || missing.contains("mouth") || missing.contains("chin") { tips.append("Face the phone straight on.") }
        return tips.joined(separator: " ")
    }

    /// A thinned point cloud for the 3D preview: every `stride`-th depth pixel within 120 mm of the nose's depth (or of
    /// the centre pixel's, if there is no nose), capped at `limit` points. Camera frame, mm.
    static func cloud(depth: [Float], width dw: Int, height dh: Int, fx: Float, fy: Float, cx: Float, cy: Float,
                      nose: SIMD3<Float>?, stride s: Int = 2, limit: Int = 40000) -> [SIMD3<Float>] {
        var centreZ: Float? = nose?.z
        if centreZ == nil {
            let z = depth[(dh / 2) * dw + dw / 2]
            if z.isFinite && z > 0 { centreZ = z * 1000 }
        }
        guard let zc = centreZ else { return [] }
        var out: [SIMD3<Float>] = []
        out.reserveCapacity(limit)
        var v = 0
        while v < dh {
            var u = 0
            while u < dw {
                let z = depth[v * dw + u]
                if z.isFinite && z > 0 {
                    let zm = z * 1000
                    if abs(zm - zc) < 120 {
                        out.append(SIMD3<Float>((Float(u) - cx) * zm / fx, (Float(v) - cy) * zm / fy, zm))
                        if out.count >= limit { return out }
                    }
                }
                u += s
            }
            v += s
        }
        return out
    }
}
