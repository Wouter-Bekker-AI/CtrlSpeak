// Aurora Glass visual pointer arrow & click burst overlay (click-through, capture-excluded).
import QtQuick

Item {
    id: cursor
    objectName: "assistantCursor"
    property bool landed: false
    property bool reducedMotion: false
    property string kind: "move"
    property int eventSeq: 0
    Accessible.ignored: true

    readonly property bool isClickKind: kind === "click" || kind === "double" || kind === "rightclick" || kind === "drag"
    readonly property color accentColor: kind === "rightclick" ? "#7954ED" : kind === "drag" ? "#0891B2" : "#1E62F5"

    function triggerBurst() {
        if (!reducedMotion) {
            pulse.restart()
            if (kind === "double") doublePulse.restart()
        } else {
            pulse.stop()
            doublePulse.stop()
            ripple.opacity = 0
            ripple2.opacity = 0
        }
        arrowCanvas.requestPaint()
    }

    onLandedChanged: {
        if (landed) triggerBurst()
        else { pulse.stop(); doublePulse.stop(); ripple.opacity = 0; ripple2.opacity = 0; arrowCanvas.requestPaint() }
    }
    onEventSeqChanged: {
        if (eventSeq > 0 && (landed || isClickKind)) triggerBurst()
        else arrowCanvas.requestPaint()
    }
    onKindChanged: arrowCanvas.requestPaint()
    onReducedMotionChanged: {
        if (reducedMotion) { pulse.stop(); doublePulse.stop(); ripple.opacity = 0; ripple2.opacity = 0 }
    }

    // Click burst ripple centered directly at exact target pixel (width/2, height/2)
    Rectangle {
        id: ripple
        objectName: "cursorClickRipple"
        anchors.centerIn: parent
        width: 26; height: width; radius: width / 2
        border.width: 2.5
        border.color: cursor.accentColor
        color: "#2638BDF8"
        opacity: 0
        ParallelAnimation {
            id: pulse
            NumberAnimation { target: ripple; property: "scale"; from: 0.55; to: 2.65; duration: 540; easing.type: Easing.OutCubic }
            NumberAnimation { target: ripple; property: "opacity"; from: 0.96; to: 0.0; duration: 540 }
        }
    }

    Rectangle {
        id: ripple2
        anchors.centerIn: parent
        width: 24; height: width; radius: width / 2
        border.width: 2
        border.color: "#06B6D4"
        color: "transparent"
        opacity: 0
        SequentialAnimation {
            id: doublePulse
            PauseAnimation { duration: 140 }
            ParallelAnimation {
                NumberAnimation { target: ripple2; property: "scale"; from: 0.55; to: 2.4; duration: 420; easing.type: Easing.OutCubic }
                NumberAnimation { target: ripple2; property: "opacity"; from: 0.88; to: 0.0; duration: 420 }
            }
        }
    }

    // High-contrast target dot right at exact click pixel (48, 48)
    Rectangle {
        anchors.centerIn: parent
        width: cursor.landed ? 12 : 9
        height: width
        radius: width / 2
        color: cursor.landed ? cursor.accentColor : "#04BBEE"
        border.width: 2
        border.color: "#FFFFFF"
        opacity: 0.95
    }

    // Unmistakable Aurora Glass pointer arrow whose sharp tip touches exact center (48, 48)
    Canvas {
        id: arrowCanvas
        objectName: "cursorArrowCanvas"
        anchors.fill: parent
        antialiasing: true
        renderStrategy: Canvas.Cooperative
        scale: cursor.landed && !cursor.reducedMotion ? 0.92 : 1.0
        transformOrigin: Item.Center
        Behavior on scale { enabled: !cursor.reducedMotion; NumberAnimation { duration: 120; easing.type: Easing.OutCubic } }

        Component.onCompleted: requestPaint()

        onPaint: {
            var ctx = getContext("2d")
            ctx.clearRect(0, 0, width, height)
            var tipX = width * 0.5
            var tipY = height * 0.5

            // Sharp pointer arrow extending down-right from exact target pixel (tipX, tipY)
            function traceArrow() {
                ctx.beginPath()
                ctx.moveTo(tipX, tipY)
                ctx.lineTo(tipX + 1, tipY + 29)
                ctx.lineTo(tipX + 9, tipY + 22)
                ctx.lineTo(tipX + 15, tipY + 34)
                ctx.lineTo(tipX + 20, tipY + 31.5)
                ctx.lineTo(tipX + 14, tipY + 19.5)
                ctx.lineTo(tipX + 24, tipY + 19)
                ctx.closePath()
            }

            // Pass 1: Soft dark shadow for readability on bright white windows
            ctx.save()
            ctx.translate(1.2, 2.0)
            traceArrow()
            ctx.fillStyle = "rgba(12, 24, 58, 0.34)"
            ctx.fill()
            ctx.restore()

            // Pass 2: Crisp 2px outer white contrast halo (legible on dark apps & video)
            ctx.save()
            traceArrow()
            ctx.lineJoin = "round"
            ctx.lineWidth = 4.2
            ctx.strokeStyle = "rgba(255, 255, 255, 0.96)"
            ctx.stroke()

            // Pass 3: Vibrant Aurora gradient fill
            var grad = ctx.createLinearGradient(tipX, tipY, tipX + 24, tipY + 32)
            if (cursor.kind === "rightclick") {
                grad.addColorStop(0.0, "#7C3AED")
                grad.addColorStop(1.0, "#3B82F6")
            } else if (cursor.kind === "drag") {
                grad.addColorStop(0.0, "#0891B2")
                grad.addColorStop(1.0, "#2563EB")
            } else {
                grad.addColorStop(0.0, "#0EA5E9")
                grad.addColorStop(0.45, "#2563EB")
                grad.addColorStop(1.0, "#1D4ED8")
            }
            ctx.fillStyle = grad
            ctx.fill()

            // Subtle inner dark rim for razor-sharp edges
            ctx.lineWidth = 1.0
            ctx.strokeStyle = "rgba(15, 36, 94, 0.55)"
            ctx.stroke()
            ctx.restore()
        }
    }
}
