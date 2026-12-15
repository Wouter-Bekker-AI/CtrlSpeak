import QtQuick
import QtQuick.Window

Item {
    id: overlay
    width: 620
    height: 108
    property var s: overlayModel ? overlayModel.state : ({muted: false, editing: false, listening: false, processing: false, reducedMotion: true})
    readonly property bool paused: s.muted || s.editing
    readonly property bool compact: width < 500
    property real ribbonPhase: 0
    readonly property color ink: "#11204b"
    readonly property color mutedInk: "#526181"

    // The native window is transparent and cannot accept focus or pointer input.
    Rectangle {
        x: 7; y: 10; width: parent.width - 14; height: parent.height - 14
        radius: height / 2
        color: overlay.paused ? "#16c3862e" : "#169085d9"
    }
    Rectangle {
        id: body
        anchors.fill: parent
        anchors.margins: 5
        radius: height / 2
        border.width: 1
        border.color: overlay.paused ? "#ebd2a7" : "#d2dcfb"
        gradient: Gradient {
            GradientStop { position: 0; color: "#fcfdff" }
            GradientStop { position: 0.5; color: overlay.paused ? "#fffaf1" : "#f4f6ff" }
            GradientStop { position: 1; color: overlay.paused ? "#fff0d9" : "#e9edff" }
        }
        Rectangle {
            anchors.fill: parent; anchors.margins: 1
            radius: height / 2; color: "transparent"
            border.width: 1; border.color: "#ffffff"
        }
    }
    Rectangle {
        x: 21; anchors.verticalCenter: parent.verticalCenter
        width: 54; height: 54; radius: 19
        color: overlay.paused ? "#ffedcd" : "#dfebff"
        Image {
            anchors.fill: parent
            source: brandIcon
            fillMode: Image.PreserveAspectFit
            smooth: true; mipmap: true
            opacity: overlay.paused ? 0.4 : 1
        }
        Rectangle {
            visible: overlay.paused
            anchors.centerIn: parent
            width: 42; height: 4; radius: 2; rotation: -45
            color: "#915a10"
        }
    }
    Column {
        x: 90; anchors.verticalCenter: parent.verticalCenter
        width: overlay.compact ? overlay.width - 114 : overlay.width - 286
        spacing: 5
        Text {
            width: parent.width; text: overlay.s.title || "Ready to dictate"
            font.family: "Segoe UI"; font.pixelSize: overlay.compact ? 15 : 16; font.weight: Font.DemiBold
            color: overlay.paused ? "#80500f" : overlay.s.phase === "error" ? "#b82e4e" : overlay.ink
            elide: Text.ElideRight
        }
        Text {
            visible: !overlay.compact && text.length > 0
            width: parent.width; text: overlay.s.detail || ""
            font.family: "Segoe UI"; font.pixelSize: 11
            color: overlay.mutedInk; elide: Text.ElideRight
        }
        Text {
            width: parent.width; text: overlay.s.hint || ""
            font.family: "Segoe UI"; font.pixelSize: 11
            color: overlay.paused ? "#80500f" : overlay.mutedInk; elide: Text.ElideRight
        }
    }
    Item {
        id: instrument
        visible: !overlay.compact
        x: overlay.width - 180; y: 19; width: 154; height: 69
        Text {
            anchors.top: parent.top; anchors.right: parent.right
            text: overlay.s.elapsed || ""
            color: overlay.mutedInk; font.family: "Segoe UI"; font.pixelSize: 10
        }
        Row {
            visible: overlay.s.listening
            anchors.horizontalCenter: parent.horizontalCenter
            y: 22; width: 151; height: 24; spacing: 3
            Repeater {
                model: overlay.s.bars || []
                Rectangle {
                    required property real modelData
                    required property int index
                    width: 5.4; height: 2 + Math.max(0, Math.min(1, modelData)) * 22
                    anchors.verticalCenter: parent.verticalCenter
                    radius: width / 2
                    color: modelData < 0.02 ? "#cbd5ee" : Qt.rgba(0.2 + index / 90, 0.65 - index / 60, 0.92, 1)
                    Behavior on height {
                        enabled: !overlay.s.reducedMotion
                        NumberAnimation { duration: 90; easing.type: Easing.OutCubic }
                    }
                }
            }
        }
        Text {
            visible: overlay.s.listening
            anchors.bottom: parent.bottom; anchors.right: parent.right
            text: overlay.s.levelLabel || ""
            color: overlay.mutedInk; font.family: "Segoe UI"; font.pixelSize: 10
        }
        Canvas {
            id: ribbon
            visible: overlay.s.processing
            anchors.fill: parent; anchors.topMargin: 15; anchors.bottomMargin: 2
            property real motion: overlay.s.reducedMotion ? 0.65 : overlay.ribbonPhase
            onMotionChanged: requestPaint()
            onVisibleChanged: requestPaint()
            onPaint: {
                let ctx = getContext("2d"); ctx.clearRect(0, 0, width, height)
                for (let strand = 0; strand < 2; strand++) {
                    for (let band = 0; band < 9; band++) {
                        ctx.beginPath()
                        for (let i = 0; i <= 100; i++) {
                            let t = i / 100 * Math.PI * 2
                            let spread = (band - 4) * 0.85
                            let x = width / 2 + Math.cos(t) * (width * 0.43 + spread)
                            let y = height / 2 + Math.sin(t) * (height * 0.27 + spread * 0.5)
                            // Two translucent closed ribbons gently pass through
                            // one another; this is activity, never fake progress.
                            y += Math.cos(t) * Math.sin(motion + strand * Math.PI) * height * 0.12
                            y += Math.sin(t * 2 + motion + strand * Math.PI) * height * 0.12
                            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y)
                        }
                        ctx.closePath()
                        ctx.lineWidth = band === 8 ? 1 : 2.5
                        ctx.strokeStyle = strand === 0 ? (band === 8 ? "#a18ada" : "#d9cff7") : (band === 8 ? "#76b9e5" : "#c7e8f9")
                        ctx.stroke()
                    }
                }
            }
        }
        Text {
            visible: !overlay.s.listening && !overlay.s.processing
            anchors.centerIn: parent
            text: overlay.paused ? "Microphone paused" : overlay.s.phase === "success" ? "✓  Inserted" : ""
            font.family: "Segoe UI"; font.pixelSize: 11
            color: overlay.paused ? "#80500f" : "#167857"
        }
    }
    NumberAnimation on ribbonPhase {
        from: 0; to: Math.PI * 2; duration: 4500; loops: Animation.Infinite
        running: !!overlay.Window.window && overlay.Window.window.visible && overlay.s.processing && !overlay.s.reducedMotion
    }
}
