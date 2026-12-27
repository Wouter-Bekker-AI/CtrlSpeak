import QtQuick
import "components"

Item {
    id: root
    objectName: "assistantAnnotations"
    property var marks: []
    property bool reducedMotion: false

    function colorTokens(name) {
        var key = String(name || "aurora").toLowerCase()
        if (key === "blue") {
            return { stroke: "#2563EB", accentEnd: "#60A5FA", fill: "#202563EB", pillBg: "#F3F8FF", pillBorder: "#3B82F6", text: "#10224A" }
        }
        if (key === "cyan") {
            return { stroke: "#0891B2", accentEnd: "#22D3EE", fill: "#2006B6D4", pillBg: "#F0FBFF", pillBorder: "#06B6D4", text: "#0E3444" }
        }
        if (key === "green") {
            return { stroke: "#059669", accentEnd: "#34D399", fill: "#2010B981", pillBg: "#EFFCF6", pillBorder: "#10B981", text: "#0D3B2B" }
        }
        if (key === "amber") {
            return { stroke: "#D97706", accentEnd: "#FBBF24", fill: "#24F59E0B", pillBg: "#FFFBF0", pillBorder: "#F59E0B", text: "#4A2C06" }
        }
        if (key === "red") {
            return { stroke: "#DC2626", accentEnd: "#FB7185", fill: "#20EF4444", pillBg: "#FFF4F5", pillBorder: "#EF4444", text: "#4C1018" }
        }
        if (key === "purple") {
            return { stroke: "#7C3AED", accentEnd: "#A78BFA", fill: "#208B5CF6", pillBg: "#F8F4FF", pillBorder: "#8B5CF6", text: "#2D135C" }
        }
        return { stroke: "#1755EB", accentEnd: "#38BDF8", fill: "#201755EB", pillBg: "#F4F8FF", pillBorder: "#4C83F7", text: "#102048" }
    }

    onMarksChanged: arrowCanvas.requestPaint()
    onWidthChanged: arrowCanvas.requestPaint()
    onHeightChanged: arrowCanvas.requestPaint()

    // Layer 1: Bounding-box highlights with translucent fill + white contrast halo
    Repeater {
        model: root.marks || []
        delegate: Item {
            required property var modelData
            required property int index
            readonly property var boxRect: modelData && modelData.rect && modelData.rect.length === 4 ? modelData.rect : null
            readonly property var tokens: root.colorTokens(modelData ? modelData.color : "aurora")
            objectName: "annotationBox-" + index
            visible: !!modelData && modelData.kind === "box" && boxRect !== null
            x: boxRect ? boxRect[0] : 0
            y: boxRect ? boxRect[1] : 0
            width: boxRect ? Math.max(8, boxRect[2]) : 0
            height: boxRect ? Math.max(8, boxRect[3]) : 0
            opacity: root.reducedMotion ? 1.0 : 0.0

            Component.onCompleted: if (!root.reducedMotion) fadeIn.start()
            NumberAnimation on opacity {
                id: fadeIn
                from: 0.0
                to: 1.0
                duration: 180
                easing.type: Easing.OutCubic
                running: false
            }

            // Outer white contrast halo for visibility on dark video & apps
            Rectangle {
                anchors.fill: parent
                anchors.margins: -2
                radius: 12
                color: "transparent"
                border.width: 2
                border.color: "#E8FFFFFF"
            }

            Rectangle {
                anchors.fill: parent
                radius: 10
                color: tokens.fill
                border.width: 3
                border.color: tokens.stroke

                Rectangle {
                    anchors.fill: parent
                    anchors.margins: 3
                    radius: 7
                    color: "transparent"
                    border.width: 1
                    border.color: "#D6FFFFFF"
                }
            }
        }
    }

    // Layer 2: Anti-aliased directional arrows and callout connectors
    Canvas {
        id: arrowCanvas
        objectName: "annotationArrowCanvas"
        anchors.fill: parent
        antialiasing: true
        renderStrategy: Canvas.Cooperative

        Component.onCompleted: requestPaint()

        onPaint: {
            var ctx = getContext("2d")
            ctx.clearRect(0, 0, width, height)
            var list = root.marks || []
            for (var i = 0; i < list.length; ++i) {
                var item = list[i]
                if (!item || !item.start || !item.end || item.start.length !== 2 || item.end.length !== 2)
                    continue
                var shouldDraw = (item.kind === "arrow")
                                 || (item.kind === "callout" && item.arrow !== false)
                                 || (item.kind === "box" && item.arrow === true)
                if (!shouldDraw)
                    continue

                var x1 = Number(item.start[0])
                var y1 = Number(item.start[1])
                var x2 = Number(item.end[0])
                var y2 = Number(item.end[1])
                var dx = x2 - x1
                var dy = y2 - y1
                var dist = Math.hypot(dx, dy)
                if (dist < 4)
                    continue

                var tokens = root.colorTokens(item.color)
                var curved = !!item.curved && dist >= 28
                var cx = (x1 + x2) * 0.5
                var cy = (y1 + y2) * 0.5
                if (curved) {
                    var bend = Math.min(28, dist * 0.16)
                    var nx = -dy / dist
                    var ny = dx / dist
                    cx += nx * bend
                    cy += ny * bend
                }

                var angle = curved ? Math.atan2(y2 - cy, x2 - cx) : Math.atan2(dy, dx)
                var headLen = Math.min(15, Math.max(10, dist * 0.28))
                var headHalfW = headLen * 0.48
                var shaftEndX = x2 - Math.cos(angle) * (headLen * 0.65)
                var shaftEndY = y2 - Math.sin(angle) * (headLen * 0.65)

                var baseX = x2 - Math.cos(angle) * headLen
                var baseY = y2 - Math.sin(angle) * headLen
                var leftX = baseX - Math.sin(angle) * headHalfW
                var leftY = baseY + Math.cos(angle) * headHalfW
                var rightX = baseX + Math.sin(angle) * headHalfW
                var rightY = baseY - Math.cos(angle) * headHalfW

                // Pass 1: White contrast halo underneath shaft & arrowhead
                ctx.save()
                ctx.lineCap = "round"
                ctx.lineJoin = "round"
                ctx.strokeStyle = "rgba(255, 255, 255, 0.92)"
                ctx.fillStyle = "rgba(255, 255, 255, 0.92)"
                ctx.lineWidth = 7.5
                ctx.beginPath()
                ctx.moveTo(x1, y1)
                if (curved) ctx.quadraticCurveTo(cx, cy, shaftEndX, shaftEndY)
                else ctx.lineTo(shaftEndX, shaftEndY)
                ctx.stroke()

                ctx.lineWidth = 3.5
                ctx.beginPath()
                ctx.moveTo(x2, y2)
                ctx.lineTo(leftX, leftY)
                ctx.lineTo(rightX, rightY)
                ctx.closePath()
                ctx.fill()
                ctx.stroke()

                // Pass 2: Aurora gradient shaft + crisp arrowhead
                var grad = ctx.createLinearGradient(x1, y1, x2, y2)
                grad.addColorStop(0.0, tokens.stroke)
                grad.addColorStop(1.0, tokens.accentEnd)
                ctx.strokeStyle = grad
                ctx.fillStyle = tokens.stroke
                ctx.lineWidth = 3.5
                ctx.beginPath()
                ctx.moveTo(x1, y1)
                if (curved) ctx.quadraticCurveTo(cx, cy, shaftEndX, shaftEndY)
                else ctx.lineTo(shaftEndX, shaftEndY)
                ctx.stroke()

                // Small start anchor dot
                ctx.beginPath()
                ctx.arc(x1, y1, 3.2, 0, Math.PI * 2)
                ctx.fill()

                // Filled arrowhead terminating on exact target point (x2, y2)
                ctx.fillStyle = tokens.stroke
                ctx.beginPath()
                ctx.moveTo(x2, y2)
                ctx.lineTo(leftX, leftY)
                ctx.lineTo(rightX, rightY)
                ctx.closePath()
                ctx.fill()
                ctx.restore()
            }
        }
    }

    // Layer 3: Frosted Aurora Glass callout / caption pills
    Repeater {
        model: root.marks || []
        delegate: Item {
            required property var modelData
            required property int index
            readonly property string labelText: modelData && modelData.text ? String(modelData.text).trim() : ""
            readonly property var lr: modelData && modelData.labelRect && modelData.labelRect.length === 4 ? modelData.labelRect : null
            readonly property var tokens: root.colorTokens(modelData ? modelData.color : "aurora")
            readonly property real pillW: lr ? Math.min(300, Math.max(lr[2], Math.ceil(labelMetrics.advanceWidth) + 34)) : 0
            readonly property real pillH: lr ? Math.max(lr[3], Math.min(112, Math.ceil(pillLabel.implicitHeight) + 16)) : 0

            TextMetrics {
                id: labelMetrics
                font.family: Theme.fontFamily
                font.pixelSize: 13
                font.weight: Font.DemiBold
                text: labelText
            }

            objectName: "annotationCallout-" + index
            visible: labelText.length > 0 && lr !== null
            x: lr ? Math.max(8, Math.min(lr[0], Math.max(8, root.width - pillW - 8))) : 0
            y: lr ? Math.max(8, Math.min(lr[1], Math.max(8, root.height - pillH - 8))) : 0
            width: pillW
            height: pillH
            opacity: root.reducedMotion ? 1.0 : 0.0

            Component.onCompleted: if (!root.reducedMotion) pillFade.start()
            NumberAnimation on opacity {
                id: pillFade
                from: 0.0
                to: 1.0
                duration: 180
                easing.type: Easing.OutCubic
                running: false
            }

            // Soft elevation shadow
            Rectangle {
                anchors.fill: parent
                anchors.topMargin: 3
                anchors.bottomMargin: -3
                anchors.leftMargin: 1
                anchors.rightMargin: -1
                radius: 13
                color: "#2C0E1E44"
            }

            // 2px crisp white outer contrast halo (OpenSky pattern)
            Rectangle {
                anchors.fill: parent
                anchors.margins: -2
                radius: 14
                color: "transparent"
                border.width: 2
                border.color: "#F2FFFFFF"
            }

            // Frosted Aurora Glass body
            Rectangle {
                anchors.fill: parent
                radius: 12
                color: tokens.pillBg
                border.width: 1.6
                border.color: tokens.pillBorder

                Rectangle {
                    anchors.left: parent.left
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    anchors.leftMargin: 7
                    anchors.topMargin: 7
                    anchors.bottomMargin: 7
                    width: 3.5
                    radius: 2
                    color: tokens.stroke
                }

                Text {
                    id: pillLabel
                    x: 17
                    anchors.verticalCenter: parent.verticalCenter
                    width: Math.max(20, pillW - 29)
                    text: labelText
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                    maximumLineCount: 4
                    elide: Text.ElideRight
                    font.family: Theme.fontFamily
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                    color: tokens.text
                }
            }
        }
    }
}
