import AppKit
import Metal
import MetalKit
import MetalPerformanceShaders
import SwiftUI

@available(macOS 12.0, *)
private struct GlassSurface: View {
    let material: Material

    var body: some View {
        Rectangle().fill(material).ignoresSafeArea().allowsHitTesting(false)
    }
}

@available(macOS 12.0, *)
private final class PassiveMaterialView: NSHostingView<GlassSurface> {
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
    override var isOpaque: Bool { false }
}

// MARK: - Native Metal Distortion Wave Shader (ported from glass-wave-renderer)

private let sweepMetalSource = """
#include <metal_stdlib>
using namespace metal;

struct SweepUniforms {
    float2 size;        // logical points
    float2 center;      // wave origin in logical points
    float radius;       // current wave radius in logical points
    float time;         // animation clock (seconds)
    float energy;       // wave energy (0..1)
    float backdropFade; // 0..1 overall blur backdrop opacity while waiting
    float sweeping;     // 0 = waiting/blurred, 1 = expanding wave
    float gravity;      // subtle inward lean while work runs
    float amplitude;    // radial lens displacement in logical points
    float lensWidth;    // lens band half-width in logical points
    float aberration;   // spectral dispersion multiplier
    float blurPeak;     // peak progressive blur radius
    float nearBlur;     // near blur threshold
    float tintStrength; // warm tangerine glass tint intensity
    float3 tintColor;   // PURE RGB tangerine accent (#d45430)
    float3 crestColor;  // warm pearl highlight (#fff4ec)
    float darkMode;     // 1 = dark, 0 = light
    float pad0;
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut sweepVertex(uint vid [[vertex_id]]) {
    const float2 pos[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    VertexOut out;
    out.position = float4(pos[vid], 0.0, 1.0);
    out.uv = float2(pos[vid].x * 0.5 + 0.5, 0.5 - pos[vid].y * 0.5);
    return out;
}

static inline float3 sampleLevel(
    texture2d<float> sharp,
    texture2d<float> nearTex,
    texture2d<float> farTex,
    sampler s,
    float2 p,
    float2 size,
    float tn,
    float tf
) {
    float2 uv = clamp(p, float2(0.5), size - 0.5) / size;
    float3 col = sharp.sample(s, uv).rgb;
    if (tn > 0.001) col = mix(col, nearTex.sample(s, uv).rgb, tn);
    if (tf > 0.001) col = mix(col, farTex.sample(s, uv).rgb, tf);
    return col;
}

// 5-tap continuous spectral dispersion weights (ported from glass-wave-renderer.ts).
constant float3 kSpectrum[5] = {
    float3(0.571, 0.000, 0.000),
    float3(0.343, 0.206, 0.000),
    float3(0.086, 0.588, 0.086),
    float3(0.000, 0.206, 0.343),
    float3(0.000, 0.000, 0.571)
};

static inline float3 sampleLensed(
    texture2d<float> sharp,
    texture2d<float> nearTex,
    texture2d<float> farTex,
    sampler s,
    float2 p,
    float2 split,
    float2 size,
    float tn,
    float tf
) {
    if (dot(split, split) < 0.0625) {
        return sampleLevel(sharp, nearTex, farTex, s, p, size, tn, tf);
    }
    float3 acc = float3(0.0);
    for (int i = 0; i < 5; i++) {
        float along = (float(i) / 4.0) * 2.0 - 1.0;
        acc += sampleLevel(sharp, nearTex, farTex, s, p + split * along, size, tn, tf) * kSpectrum[i];
    }
    return acc;
}

fragment float4 sweepFragment(
    VertexOut in [[stage_in]],
    constant SweepUniforms& u [[buffer(0)]],
    texture2d<float> sharpTex [[texture(0)]],
    texture2d<float> nearTex  [[texture(1)]],
    texture2d<float> farTex   [[texture(2)]]
) {
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 p = in.uv * u.size;
    float2 raw = p - u.center;
    float r = max(length(raw), 1.0);
    float2 n = raw / r;

    // Center-localized blur mask: softly frosts only the center around the progress
    // capsule while keeping the outer workspace crisp and legible.
    float blurRadius = clamp(min(u.size.x, u.size.y) * 0.30, 210.0, 340.0);
    float centerMask = exp(-pow(r / blurRadius, 2.2));

    // Waiting & Strike phases: center-focused blur + inward contraction toward center
    // as energy gathers, with a warm tangerine aura concentrated behind the capsule.
    if (u.sweeping < 0.5) {
        float pull = u.gravity * (1.0 - exp(-r / 240.0)) * exp(-r / 900.0);
        float2 samplePos = p + n * pull;
        float localBlur = centerMask * u.backdropFade;
        float tn = smoothstep(0.0, 0.42, localBlur);
        float tf = smoothstep(0.24, 0.96, localBlur);
        float3 col = sampleLevel(sharpTex, nearTex, farTex, lin, samplePos, u.size, tn, tf);
        // Subtle veil localized around the center capsule only (no full-screen dimming).
        float3 veil = u.darkMode > 0.5 ? float3(0.04, 0.05, 0.06) : float3(0.95, 0.96, 0.98);
        col = mix(col, veil, 0.24 * localBlur);
        // Warm tangerine energy aura concentrating around the center capsule.
        float coreGlow = exp(-pow(r / (175.0 + 65.0 * u.energy), 2.0));
        col += u.tintColor * (coreGlow * (0.14 + 0.34 * u.energy) * u.backdropFade);
        col += u.crestColor * (exp(-pow(r / 105.0, 2.0)) * 0.14 * u.energy * u.backdropFade);
        return float4(clamp(col, 0.0, 1.0), u.backdropFade);
    }

    // Sweeping phase: organic undulating radial wave bursting outward while the
    // page rebounds from its inward strike.
    float angle = atan2(raw.y, raw.x);
    float bend = 0.62 * sin(2.0 * angle + u.time * 1.15)
               + 0.38 * sin(3.0 * angle - u.time * 1.55 + 1.7);
    float swell = 16.0 * u.energy;
    float d = (r - u.radius) + swell * bend;

    // Behind the wave: smooth reveal back to the crisp live workspace (alpha -> 0).
    float tail = u.lensWidth * 1.75;
    float alpha = smoothstep(-tail, u.lensWidth * 0.25, d) * u.backdropFade;
    if (alpha < 0.002) {
        return float4(0.0);
    }

    // Asymmetric Gaussian optical lens displacement + residual inward gravity rebound + 5-tap dispersion.
    float lu = d / (u.lensWidth * (d > 0.0 ? 0.82 : 1.55));
    float lift = exp(-lu * lu);
    float2 swollen = n * (u.energy * u.amplitude * lift);
    float residualPull = u.gravity * (1.0 - exp(-r / 240.0)) * exp(-r / 900.0);
    float2 samplePos = p - swollen + n * residualPull;
    float2 split = (swollen - n * residualPull * 0.35) * u.aberration;

    // Localized blur: ahead of the wave only the center spotlight stays blurred;
    // the outer screen stays crisp until the refracting wave crest itself passes over it.
    float aheadMask = smoothstep(-u.lensWidth * 0.35, u.lensWidth * 0.9, d);
    float aheadBlur = aheadMask * centerMask;
    float bu = d / (d > 0.0 ? u.lensWidth * 0.95 : u.lensWidth * 1.45);
    float crestBlur = u.energy * u.blurPeak * exp(-bu * bu);
    float totalBlur = max(crestBlur, aheadBlur * u.blurPeak * 0.85);
    float tn = clamp(totalBlur / max(u.nearBlur, 1e-3), 0.0, 1.0);
    tn = tn * tn * (3.0 - 2.0 * tn);
    float tf = clamp((totalBlur - u.nearBlur) / max(u.blurPeak - u.nearBlur, 1e-3), 0.0, 1.0);
    tf = tf * tf * (3.0 - 2.0 * tf);

    float3 col = sampleLensed(sharpTex, nearTex, farTex, lin, samplePos, split, u.size, tn, tf);

    // Subtle veil localized to the center ahead of the wave only.
    float3 veil = u.darkMode > 0.5 ? float3(0.04, 0.05, 0.06) : float3(0.95, 0.96, 0.98);
    col = mix(col, veil, 0.24 * aheadBlur * u.backdropFade);

    // Warm PURE RGB tangerine caustic sheen + crisp pearl specular ridge along the glass wave.
    float tintBand = exp(-pow((d + u.lensWidth * 0.18) / (u.lensWidth * 0.72), 2.0));
    float crest = exp(-pow(d / (u.lensWidth * 0.24), 2.0));
    col = mix(col, col + u.tintColor * 0.42, tintBand * u.tintStrength * u.energy);
    col += u.crestColor * (crest * 0.22 * u.energy);

    // Subtle edge glow as the wave approaches the screen perimeter.
    float2 edgeDist = min(p, u.size - p);
    float minEdge = min(edgeDist.x, edgeDist.y);
    float edgeGlow = exp(-minEdge / 36.0) * lift * u.energy * 0.18;
    col += u.tintColor * edgeGlow;

    return float4(clamp(col, 0.0, 1.0), alpha);
}
"""

private struct SweepUniformsSwift {
    var size: SIMD2<Float>
    var center: SIMD2<Float>
    var radius: Float
    var time: Float
    var energy: Float
    var backdropFade: Float
    var sweeping: Float
    var gravity: Float
    var amplitude: Float
    var lensWidth: Float
    var aberration: Float
    var blurPeak: Float
    var nearBlur: Float
    var tintStrength: Float
    var tintColor: SIMD3<Float>
    var crestColor: SIMD3<Float>
    var darkMode: Float
    var pad0: Float
}

@available(macOS 14.0, *)
private final class PassiveMetalSweepView: MTKView, MTKViewDelegate {
    private var commandQueue: MTLCommandQueue!
    private var pipeline: MTLRenderPipelineState!
    private var sharpTex: MTLTexture!
    private var nearTex: MTLTexture!
    private var farTex: MTLTexture!

    private var startTime: CFTimeInterval = CACurrentMediaTime()
    private var strikeStartTime: CFTimeInterval = 0
    private var sweepStartTime: CFTimeInterval = 0
    private var dismissStartTime: CFTimeInterval = 0
    private var phase: Int = 0 // 0=entering, 1=running(gather), 2=strike(charge), 3=sweeping(burst), 4=dismissing
    private var sweepDuration: Double = 1.90
    private var isStartupBurst: Bool = false
    private var darkMode: Float = 1.0

    // Native macOS 26 NSGlassEffectView progress pill centered in the overlay.
    private var cardContainer: NSView!
    private var glassCard: NSView!
    private var titleLabel: NSTextField!
    private var percentLabel: NSTextField!
    private var trackLayer: CALayer!
    private var fillLayer: CAGradientLayer!
    private var targetFraction: Double = -1.0
    private var displayFraction: Double = 0.0
    private var strikeStartFraction: Double = 0.0
    private var strikeDuration: Double = 0.10
    private var lastRenderedPct: Int = -1
    private var lastFillWidth: CGFloat = -1.0
    private var lastCardAlpha: CGFloat = -1.0
    private var onFinished: (() -> Void)?

    override func hitTest(_ point: NSPoint) -> NSView? { nil }
    override var isOpaque: Bool { false }

    init?(
        frame: NSRect,
        rgbaPtr: UnsafeRawPointer,
        texWidth: Int,
        texHeight: Int,
        dark: Bool,
        instantBurst: Bool = false,
        onFinished: @escaping () -> Void
    ) {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else { return nil }
        super.init(frame: frame, device: device)
        self.commandQueue = queue
        self.darkMode = dark ? 1.0 : 0.0
        self.onFinished = onFinished
        self.colorPixelFormat = .bgra8Unorm
        self.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        self.layer?.isOpaque = false
        self.framebufferOnly = true
        self.preferredFramesPerSecond = 120
        self.enableSetNeedsDisplay = false
        self.isPaused = false
        self.autoresizingMask = [.width, .height]
        self.delegate = self

        guard buildPipeline(device: device),
              buildTextures(device: device, rgbaPtr: rgbaPtr, width: texWidth, height: texHeight) else {
            return nil
        }
        buildNativeGlassCard(dark: dark)
        layoutCard()
        let now = CACurrentMediaTime()
        self.startTime = now
        if instantBurst {
            self.isStartupBurst = true
            self.phase = 3
            self.sweepStartTime = now
            self.sweepDuration = 2.55
            self.cardContainer.alphaValue = 0.0
            self.cardContainer.isHidden = true
            self.lastCardAlpha = 0.0
        }
    }

    required init(coder: NSCoder) { fatalError("init(coder:) not used") }

    private func buildPipeline(device: MTLDevice) -> Bool {
        do {
            let lib = try device.makeLibrary(source: sweepMetalSource, options: nil)
            guard let vf = lib.makeFunction(name: "sweepVertex"),
                  let ff = lib.makeFunction(name: "sweepFragment") else { return false }
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vf
            desc.fragmentFunction = ff
            desc.colorAttachments[0].pixelFormat = .bgra8Unorm
            desc.colorAttachments[0].isBlendingEnabled = true
            desc.colorAttachments[0].rgbBlendOperation = .add
            desc.colorAttachments[0].alphaBlendOperation = .add
            desc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            desc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            desc.colorAttachments[0].sourceAlphaBlendFactor = .one
            desc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
            self.pipeline = try device.makeRenderPipelineState(descriptor: desc)
            return true
        } catch {
            return false
        }
    }

    private func buildTextures(device: MTLDevice, rgbaPtr: UnsafeRawPointer, width: Int, height: Int) -> Bool {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: width, height: height, mipmapped: false
        )
        desc.usage = [.shaderRead, .shaderWrite]
        guard let sharp = device.makeTexture(descriptor: desc),
              let near = device.makeTexture(descriptor: desc),
              let far = device.makeTexture(descriptor: desc) else { return false }
        sharp.replace(
            region: MTLRegionMake2D(0, 0, width, height),
            mipmapLevel: 0,
            withBytes: rgbaPtr,
            bytesPerRow: width * 4
        )
        // Generate two GPU Gaussian-blurred copies via MetalPerformanceShaders (<0.5ms).
        if let cmd = commandQueue.makeCommandBuffer() {
            let blurNear = MPSImageGaussianBlur(device: device, sigma: 6.0)
            blurNear.edgeMode = .clamp
            blurNear.encode(commandBuffer: cmd, sourceTexture: sharp, destinationTexture: near)
            let blurFar = MPSImageGaussianBlur(device: device, sigma: 22.0)
            blurFar.edgeMode = .clamp
            blurFar.encode(commandBuffer: cmd, sourceTexture: sharp, destinationTexture: far)
            cmd.commit()
            cmd.waitUntilCompleted()
        }
        self.sharpTex = sharp
        self.nearTex = near
        self.farTex = far
        return true
    }

    private func buildNativeGlassCard(dark: Bool) {
        let cardW: CGFloat = 344
        let cardH: CGFloat = 86
        let container = NSView(frame: NSRect(x: 0, y: 0, width: cardW, height: cardH))
        container.wantsLayer = true
        container.alphaValue = 0.0

        let glass: NSView
        if #available(macOS 26.0, *) {
            let g = NSGlassEffectView(frame: container.bounds)
            g.style = .regular
            g.cornerRadius = 22.0
            g.autoresizingMask = [.width, .height]
            glass = g
        } else {
            let v = NSVisualEffectView(frame: container.bounds)
            v.material = .hudWindow
            v.blendingMode = .withinWindow
            v.state = .active
            v.wantsLayer = true
            v.layer?.cornerRadius = 22.0
            v.layer?.masksToBounds = true
            v.autoresizingMask = [.width, .height]
            glass = v
        }
        container.addSubview(glass)

        let content = NSView(frame: container.bounds)
        content.wantsLayer = true
        content.autoresizingMask = [.width, .height]

        let textColor = dark ? NSColor.white : NSColor(white: 0.12, alpha: 1.0)
        let mutedColor = dark ? NSColor(white: 1.0, alpha: 0.78) : NSColor(white: 0.25, alpha: 0.85)

        let title = NSTextField(labelWithString: "正在导出 TIFF…")
        title.font = NSFont.systemFont(ofSize: 13, weight: .semibold)
        title.textColor = textColor
        title.lineBreakMode = .byTruncatingMiddle
        title.frame = NSRect(x: 20, y: cardH - 36, width: cardW - 92, height: 20)
        content.addSubview(title)

        let pct = NSTextField(labelWithString: "…")
        pct.font = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .medium)
        pct.textColor = mutedColor
        pct.alignment = .right
        pct.frame = NSRect(x: cardW - 72, y: cardH - 36, width: 52, height: 20)
        content.addSubview(pct)

        let track = CALayer()
        track.frame = CGRect(x: 20, y: 20, width: cardW - 40, height: 6)
        track.cornerRadius = 3
        track.masksToBounds = true
        track.backgroundColor = (dark ? NSColor(white: 1.0, alpha: 0.18) : NSColor(white: 0.0, alpha: 0.12)).cgColor
        content.layer?.addSublayer(track)

        let fill = CAGradientLayer()
        fill.frame = CGRect(x: 0, y: 0, width: 0, height: 6)
        fill.cornerRadius = 3
        fill.startPoint = CGPoint(x: 0, y: 0.5)
        fill.endPoint = CGPoint(x: 1, y: 0.5)
        fill.colors = [
            NSColor(srgbRed: 0.78, green: 0.28, blue: 0.14, alpha: 1.0).cgColor,
            NSColor(srgbRed: 0.83, green: 0.33, blue: 0.19, alpha: 1.0).cgColor,
            NSColor(srgbRed: 1.00, green: 0.58, blue: 0.44, alpha: 1.0).cgColor,
        ]
        track.addSublayer(fill)

        if #available(macOS 26.0, *), let g = glass as? NSGlassEffectView {
            g.contentView = content
        } else {
            glass.addSubview(content)
        }
        self.addSubview(container)
        self.cardContainer = container
        self.glassCard = glass
        self.titleLabel = title
        self.percentLabel = pct
        self.trackLayer = track
        self.fillLayer = fill
    }

    private func layoutCard() {
        guard let c = cardContainer else { return }
        let b = self.bounds
        let sz = c.frame.size
        c.setFrameOrigin(NSPoint(x: round((b.width - sz.width) * 0.5), y: round((b.height - sz.height) * 0.5)))
    }

    override func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        layoutCard()
    }

    func updateProgress(fraction: Double, message: String) {
        if phase >= 2 { return }
        if fraction >= 0 {
            targetFraction = max(targetFraction, min(1.0, max(0.0, fraction)))
        }
        if !message.isEmpty {
            titleLabel.stringValue = message
        }
    }

    func finishSuccess(summary: String) {
        if phase >= 2 { return }
        strikeStartFraction = min(1.0, max(0.0, displayFraction))
        // If progress already reached near 100%, release almost immediately;
        // if export finished very fast, smoothly complete the final pull to 100% in 0.16s then burst.
        strikeDuration = strikeStartFraction >= 0.88 ? 0.07 : 0.16
        phase = 2
        strikeStartTime = CACurrentMediaTime()
        targetFraction = 1.0
        displayFraction = 1.0
        titleLabel.stringValue = summary.isEmpty ? "✓ 导出完成" : "✓ \(summary)"
        percentLabel.stringValue = "100%"
        lastRenderedPct = 100
        let fullW = trackLayer.bounds.width
        lastFillWidth = fullW
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        fillLayer.frame = CGRect(x: 0, y: 0, width: fullW, height: 6)
        CATransaction.commit()
        if #available(macOS 26.0, *), let g = glassCard as? NSGlassEffectView {
            g.tintColor = NSColor(srgbRed: 0.83, green: 0.33, blue: 0.19, alpha: 0.48)
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + strikeDuration) { [weak self] in
            guard let self = self, self.phase == 2 else { return }
            self.phase = 3
            self.sweepStartTime = CACurrentMediaTime()
        }
    }

    func dismissCancel() {
        if phase == 4 { return }
        phase = 4
        dismissStartTime = CACurrentMediaTime()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        layoutCard()
    }

    func draw(in view: MTKView) {
        let now = CACurrentMediaTime()
        let elapsed = now - startTime

        var backdropFade: Float = 1.0
        var cardAlpha: CGFloat = 1.0
        var sweeping: Float = 0.0
        var radius: Float = 0.0
        var energy: Float = 0.0
        var gravity: Float = 0.0

        let w = Float(max(1.0, bounds.width))
        let h = Float(max(1.0, bounds.height))
        let maxR = hypot(w * 0.5, h * 0.5) * 1.24

        if phase == 0 || phase == 1 {
            // Smooth monotonic progress tracking: zero pulsing/bouncing.
            // Contraction & charge intensify strictly as progress approaches 100%.
            if phase == 0 {
                let t = min(1.0, elapsed / 0.28)
                let ease = Float(1.0 - pow(1.0 - t, 3.0))
                backdropFade = ease
                cardAlpha = CGFloat(ease)
                if t >= 1.0 { phase = 1 }
            }
            if targetFraction >= 0 {
                let next = displayFraction + (targetFraction - displayFraction) * 0.16
                displayFraction = max(displayFraction, min(1.0, next))
                let clamped = min(1.0, max(0.0, displayFraction))
                let pct = Int(round(clamped * 100.0))
                if pct != lastRenderedPct {
                    lastRenderedPct = pct
                    percentLabel.stringValue = "\(pct)%"
                }
                let newW = trackLayer.bounds.width * CGFloat(clamped)
                if abs(newW - lastFillWidth) > 0.25 {
                    lastFillWidth = newW
                    CATransaction.begin()
                    CATransaction.setDisableActions(true)
                    fillLayer.frame = CGRect(x: 0, y: 0, width: newW, height: 6)
                    CATransaction.commit()
                }
            } else {
                // Before first determinate tick, creep gently to 12% without oscillating.
                displayFraction = min(0.12, displayFraction + 0.0012)
                let tw = trackLayer.bounds.width
                let sw = tw * 0.30
                let u = CGFloat((elapsed * 0.85).truncatingRemainder(dividingBy: 1.0))
                CATransaction.begin()
                CATransaction.setDisableActions(true)
                fillLayer.frame = CGRect(x: (tw + sw) * u - sw, y: 0, width: sw, height: 6)
                CATransaction.commit()
            }
            let p = Float(min(1.0, max(0.0, displayFraction)))
            let tension = pow(p, 1.25)
            gravity = (16.0 + 104.0 * tension) * backdropFade
            energy = (0.14 + 0.86 * tension) * backdropFade
        } else if phase == 2 {
            // Final crisp pull to peak 100% contraction right before instant release.
            let t = min(1.0, (now - strikeStartTime) / max(0.01, strikeDuration))
            let ease = Float(1.0 - pow(1.0 - t, 2.0))
            let p = Float(strikeStartFraction) + (1.0 - Float(strikeStartFraction)) * ease
            let tension = pow(p, 1.25)
            backdropFade = 1.0
            cardAlpha = 1.0
            gravity = 16.0 + 104.0 * tension      // smoothly hits 120pt peak at 100%
            energy = 0.14 + 0.86 * tension
        } else if phase == 3 {
            // Sudden release & elastic outward rebound at the moment export completes
            // (or slower fast-out / slow-settle elastic wave on app startup).
            let t = min(1.0, (now - sweepStartTime) / sweepDuration)
            let ease = isStartupBurst
                ? (1.0 - pow(1.0 - t, 4.6))   // 前面快，后面慢的丝滑减速曲线
                : (1.0 - pow(1.0 - t, 3.4))
            sweeping = 1.0
            radius = Float(ease) * maxR
            // Spring release from peak contraction through outward elastic overshoot.
            let rebound = isStartupBurst
                ? Float(exp(-t * 4.8) * cos(t * 8.2))
                : Float(exp(-t * 8.0) * cos(t * 13.5))
            gravity = (isStartupBurst ? 105.0 : 120.0) * max(-0.34, rebound)
            let fadeIn = Float(min(1.0, t / 0.05))
            let fadeOut = Float(min(1.0, (1.0 - t) / (isStartupBurst ? 0.38 : 0.32)))
            energy = fadeIn * fadeOut
            backdropFade = Float(min(1.0, (1.0 - t) / (isStartupBurst ? 0.30 : 0.24)))
            // Capsule dissolves cleanly into the emerging wave without fractional scale artifacts.
            if cardContainer.isHidden && lastCardAlpha == 0.0 {
                cardAlpha = 0.0
            } else {
                let popT = min(1.0, t / 0.18)
                cardAlpha = CGFloat(max(0.0, 1.0 - popT))
            }
            if t >= 1.0 {
                self.isPaused = true
                let cb = self.onFinished
                self.onFinished = nil
                DispatchQueue.main.async { cb?() }
                return
            }
        } else if phase == 4 {
            let t = min(1.0, (now - dismissStartTime) / 0.26)
            let rem = Float(1.0 - t)
            backdropFade = rem
            cardAlpha = CGFloat(rem)
            gravity = Float(16.0 + 104.0 * pow(min(1.0, max(0.0, displayFraction)), 1.25)) * rem
            if t >= 1.0 {
                self.isPaused = true
                let cb = self.onFinished
                self.onFinished = nil
                DispatchQueue.main.async { cb?() }
                return
            }
        }

        // Keep NSGlassEffectView strictly at integer identity bounds (no fractional
        // CATransform3DScale) and only touch alphaValue when it changes, eliminating
        // macOS 26 glass rim black-border flicker.
        if abs(cardAlpha - lastCardAlpha) > 0.003 {
            lastCardAlpha = cardAlpha
            cardContainer.alphaValue = cardAlpha
            cardContainer.isHidden = cardAlpha < 0.01
        }

        guard let rpd = currentRenderPassDescriptor,
              let drawable = currentDrawable,
              let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) else { return }

        var uniforms = SweepUniformsSwift(
            size: SIMD2<Float>(w, h),
            center: SIMD2<Float>(w * 0.5, h * 0.5),
            radius: radius,
            time: Float(elapsed),
            energy: energy,
            backdropFade: backdropFade,
            sweeping: sweeping,
            gravity: gravity,
            amplitude: 48.0,
            lensWidth: max(84.0, min(150.0, maxR * 0.13)),
            aberration: 0.46,
            blurPeak: 20.0,
            nearBlur: 5.5,
            tintStrength: 0.38,
            tintColor: SIMD3<Float>(0.831, 0.329, 0.188),   // #d45430 PURE RGB tangerine
            crestColor: SIMD3<Float>(1.000, 0.957, 0.925),  // #fff4ec warm pearl
            darkMode: darkMode,
            pad0: 0
        )

        enc.setRenderPipelineState(pipeline)
        enc.setFragmentBytes(&uniforms, length: MemoryLayout<SweepUniformsSwift>.stride, index: 0)
        enc.setFragmentTexture(sharpTex, index: 0)
        enc.setFragmentTexture(nearTex, index: 1)
        enc.setFragmentTexture(farTex, index: 2)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        cmd.present(drawable)
        cmd.commit()
    }
}

@available(macOS 12.0, *)
@objc(PUREUltraThinBridge)
final class PUREUltraThinBridge: NSObject {
    @MainActor private static var activeSweeps: [ObjectIdentifier: NSView] = [:]

    @objc @MainActor static func makeView() -> NSView {
        return makeSurface(.ultraThinMaterial)
    }

    @objc @MainActor static func makeThickView() -> NSView {
        return makeSurface(.thickMaterial)
    }

    @objc @MainActor static func makeGlassView(_ regular: Bool) -> NSView? {
        if #available(macOS 26.0, *) {
            let effect = NSGlassEffectView(frame: .zero)
            effect.style = regular ? .regular : .clear
            effect.autoresizingMask = [.width, .height]
            return effect
        }
        return nil
    }

    @objc @MainActor static func beginMetalSweep(
        _ container: NSView,
        rgbaData: NSData,
        width: Int,
        height: Int,
        dark: Bool
    ) -> Bool {
        guard #available(macOS 14.0, *), width > 0, height > 0,
              rgbaData.length >= width * height * 4 else { return false }
        let key = ObjectIdentifier(container)
        if let old = activeSweeps.removeValue(forKey: key) {
            (old as? MTKView)?.isPaused = true
            old.removeFromSuperview()
        }
        guard let view = PassiveMetalSweepView(
            frame: container.bounds,
            rgbaPtr: rgbaData.bytes,
            texWidth: width,
            texHeight: height,
            dark: dark,
            onFinished: {
                if let existing = activeSweeps[key] {
                    existing.removeFromSuperview()
                    activeSweeps.removeValue(forKey: key)
                }
            }
        ) else { return false }
        container.addSubview(view, positioned: .above, relativeTo: nil)
        activeSweeps[key] = view
        return true
    }

    @objc @MainActor static func playMetalBurst(
        _ container: NSView,
        rgbaData: NSData,
        width: Int,
        height: Int,
        dark: Bool
    ) -> Bool {
        guard #available(macOS 14.0, *), width > 0, height > 0,
              rgbaData.length >= width * height * 4 else { return false }
        let key = ObjectIdentifier(container)
        if let old = activeSweeps.removeValue(forKey: key) {
            (old as? MTKView)?.isPaused = true
            old.removeFromSuperview()
        }
        guard let view = PassiveMetalSweepView(
            frame: container.bounds,
            rgbaPtr: rgbaData.bytes,
            texWidth: width,
            texHeight: height,
            dark: dark,
            instantBurst: true,
            onFinished: {
                if let existing = activeSweeps[key] {
                    existing.removeFromSuperview()
                    activeSweeps.removeValue(forKey: key)
                }
            }
        ) else { return false }
        container.addSubview(view, positioned: .above, relativeTo: nil)
        activeSweeps[key] = view
        return true
    }

    @objc @MainActor static func updateMetalSweep(_ container: NSView, fraction: Double, message: NSString) {
        guard #available(macOS 14.0, *) else { return }
        if let view = activeSweeps[ObjectIdentifier(container)] as? PassiveMetalSweepView {
            view.updateProgress(fraction: fraction, message: message as String)
        }
    }

    @objc @MainActor static func completeMetalSweep(_ container: NSView, success: Bool, summary: NSString) {
        guard #available(macOS 14.0, *) else { return }
        if let view = activeSweeps[ObjectIdentifier(container)] as? PassiveMetalSweepView {
            if success {
                view.finishSuccess(summary: summary as String)
            } else {
                view.dismissCancel()
            }
        }
    }

    @MainActor private static func makeSurface(_ material: Material) -> NSView {
        let view = PassiveMaterialView(rootView: GlassSurface(material: material))
        view.autoresizingMask = [.width, .height]
        return view
    }
}
