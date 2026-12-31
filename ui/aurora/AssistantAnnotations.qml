import QtQuick
import "components"

Item {
    id: root
    objectName: "assistantAnnotations"
    property var marks: []
    property bool reducedMotion: false

    readonly property bool hasSpotlight: {
        var list = marks || []
        for (var i = 0; i < list.length; ++i) {
            if (list[i] && list[i].spotlight === true) return true
        }
        return false
    }

    function colorTokens(name) {
        var key = String(name || "aurora").toLowerCase()
        if (key === "blue") {
            return { stroke: "#2563EB", accentEnd: "#60A5FA", fill: "#202563EB", pillBg: "#F3F8FF", pillBorder: "#3B82F6", text: "#10224A", chipBg: "#DCEAFF" }
        }
        if (key === "cyan") {
            return { stroke: "#0891B2", accentEnd: "#22D3EE", fill: "#2006B6D4", pillBg: "#F0FBFF", pillBorder: "#06B6D4", text: "#0E3444", chipBg: "#D2F4FB" }
        }
        if (key === "green") {
            return { stroke: "#059669", accentEnd: "#34D399", fill: "#2010B981", pillBg: "#EFFCF6", pillBorder: "#10B981", text: "#0D3B2B", chipBg: "#D2F6E7" }
        }
        if (key === "amber") {
            return { stroke: "#D97706", accentEnd: "#FBBF24", fill: "#24F59E0B", pillBg: "#FFFBF0", pillBorder: "#F59E0B", text: "#4A2C06", chipBg: "#FCE8BD" }
        }
        if (key === "red") {
            return { stroke: "#DC2626", accentEnd: "#FB7185", fill: "#20EF4444", pillBg: "#FFF4F5", pillBorder: "#EF4444", text: "#4C1018", chipBg: "#FDD8DD" }
        }
        if (key === "purple") {
            return { stroke: "#7C3AED", accentEnd: "#A78BFA", fill: "#208B5CF6", pillBg: "#F8F4FF", pillBorder: "#8B5CF6", text: "#2D135C", chipBg: "#E9DDFF" }
        }
        return { stroke: "#1755EB", accentEnd: "#38BDF8", fill: "#201755EB", pillBg: "#F4F8FF", pillBorder: "#4C83F7", text: "#102048", chipBg: "#DCEAFF" }
    }

    function roundedRectPath(ctx, x, y, w, h, r) {
        var radius = Math.min(r, w * 0.5, h * 0.5)
        ctx.beginPath()
        ctx.moveTo(x + radius, y)
        ctx.lineTo(x + w - radius, y)
        ctx.arcTo(x + w, y, x + w, y + radius, radius)
        ctx.lineTo(x + w, y + h - radius)
        ctx.arcTo(x + w, y + h, x + w - radius, y + h, radius)
        ctx.lineTo(x + radius, y + h)
        ctx.arcTo(x, y + h, x, y + h - radius, radius)
        ctx.lineTo(x, y + radius)
        ctx.arcTo(x, y, x + radius, y, radius)
        ctx.closePath()
    }

    function repaintCanvases() {
        spotlightCanvas.requestPaint()
        circleCanvas.requestPaint()
        arrowCanvas.requestPaint()
    }

    onMarksChanged: repaintCanvases()
    onWidthChanged: repaintCanvases()
    onHeightChanged: repaintCanvases()

    // Layer 0: Full-monitor spotlight dimmer with destination-out target cutouts
    Canvas {
        id: spotlightCanvas
        objectName: "annotationSpotlightCanvas"
        anchors.fill: parent
        visible: root.hasSpotlight
        antialiasing: true
        renderStrategy: Canvas.Cooperative

        Component.onCompleted: requestPaint()

        onPaint: {
            var ctx = getContext("2d")
            ctx.clearRect(0, 0, width, height)
            if (!root.hasSpotlight)
                return

            ctx.save()
            ctx.globalCompositeOperation = "source-over"
            ctx.fillStyle = "rgba(11, 18, 36, 0.42)"
            ctx.fillRect(0, 0, width, height)

            ctx.globalCompositeOperation = "destination-out"
            ctx.fillStyle = "rgba(0, 0, 0, 1.0)"
            var list = root.marks || []
            for (var i = 0; i < list.length; ++i) {
                var item = list[i]
                if (!item || item.spotlight !== true)
                    continue
                var target = (item.rect && item.rect.length === 4) ? item.rect
                             : (item.targetRect && item.targetRect.length === 4) ? item.targetRect : null
                if (item.kind === "circle" && target) {
                    var cx = Number(target[0]) + Number(target[2]) * 0.5
                    var cy = Number(target[1]) + Number(target[3]) * 0.5
                    var rx = Math.max(10, Number(target[2]) * 0.5 + 8)
                    var ry = Math.max(10, Number(target[3]) * 0.5 + 8)
                    ctx.save()
                    ctx.translate(cx, cy)
                    ctx.scale(rx, ry)
                    ctx.beginPath()
                    ctx.arc(0, 0, 1.0, 0, Math.PI * 2)
                    ctx.closePath()
                    ctx.restore()
                    ctx.fill()
                } else if (target) {
                    var pad = 8
                    var bx = Number(target[0]) - pad
                    var by = Number(target[1]) - pad
                    var bw = Math.max(16, Number(target[2]) + pad * 2)
                    var bh = Math.max(16, Number(target[3]) + pad * 2)
                    root.roundedRectPath(ctx, bx, by, bw, bh, 14)
                    ctx.fill()
                } else if (item.end && item.end.length === 2) {
                    ctx.beginPath()
                    ctx.arc(Number(item.end[0]), Number(item.end[1]), 34, 0, Math.PI * 2)
                    ctx.closePath()
                    ctx.fill()
                }
            }
            ctx.restore()
        }
    }

    // Layer 1A: Bounding-box highlights (for "box" and target-rect "step" marks)
    Repeater {
        model: root.marks || []
        delegate: Item {
            required property var modelData
            required property int index
            readonly property var boxRect: modelData && modelData.rect && modelData.rect.length === 4 ? modelData.rect : null
            readonly property var tokens: root.colorTokens(modelData ? modelData.color : "aurora")
            objectName: "annotationBox-" + index
            visible: !!modelData && (modelData.kind === "box" || modelData.kind === "step") && boxRect !== null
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

    // Layer 1B: Radial circle / ellipse highlights (for "circle" marks)
    Canvas {
        id: circleCanvas
        objectName: "annotationCircleCanvas"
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
                if (!item || item.kind !== "circle")
                    continue
                var target = (item.rect && item.rect.length === 4) ? item.rect
                             : (item.targetRect && item.targetRect.length === 4) ? item.targetRect : null
                if (!target)
                    continue
                var rx = Math.max(6, Number(target[2]) * 0.5)
                var ry = Math.max(6, Number(target[3]) * 0.5)
                var cx = Number(target[0]) + rx
                var cy = Number(target[1]) + ry
                var tokens = root.colorTokens(item.color)

                ctx.save()
                ctx.save()
                ctx.translate(cx, cy)
                ctx.scale(rx, ry)
                ctx.beginPath()
                ctx.arc(0, 0, 1.0, 0, Math.PI * 2)
                ctx.closePath()
                ctx.restore()
                ctx.fillStyle = tokens.fill
                ctx.fill()

                ctx.save()
                ctx.translate(cx, cy)
                ctx.scale(rx + 2, ry + 2)
                ctx.beginPath()
                ctx.arc(0, 0, 1.0, 0, Math.PI * 2)
                ctx.closePath()
                ctx.restore()
                ctx.strokeStyle = "rgba(255, 255, 255, 0.92)"
                ctx.lineWidth = 4.0
                ctx.stroke()

                ctx.save()
                ctx.translate(cx, cy)
                ctx.scale(rx, ry)
                ctx.beginPath()
                ctx.arc(0, 0, 1.0, 0, Math.PI * 2)
                ctx.closePath()
                ctx.restore()
                ctx.strokeStyle = tokens.stroke
                ctx.lineWidth = 3.2
                ctx.stroke()

                if (rx > 8 && ry > 8) {
                    ctx.save()
                    ctx.translate(cx, cy)
                    ctx.scale(rx - 3, ry - 3)
                    ctx.beginPath()
                    ctx.arc(0, 0, 1.0, 0, Math.PI * 2)
                    ctx.closePath()
                    ctx.restore()
                    ctx.strokeStyle = "rgba(255, 255, 255, 0.80)"
                    ctx.lineWidth = 1.0
                    ctx.stroke()
                }
                ctx.restore()
            }
        }
    }

    Repeater {
        model: root.marks || []
        delegate: Item {
            required property var modelData
            required property int index
            readonly property var boxRect: modelData && modelData.rect && modelData.rect.length === 4 ? modelData.rect
                                           : (modelData && modelData.targetRect && modelData.targetRect.length === 4 ? modelData.targetRect : null)
            objectName: "annotationCircle-" + index
            visible: !!modelData && modelData.kind === "circle" && boxRect !== null
            x: boxRect ? boxRect[0] : 0
            y: boxRect ? boxRect[1] : 0
            width: boxRect ? Math.max(12, boxRect[2]) : 0
            height: boxRect ? Math.max(12, boxRect[3]) : 0
        }
    }

    // Layer 2: Anti-aliased directional arrows and callout/step connectors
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
                                 || (item.kind === "step" && item.arrow !== false)
                                 || ((item.kind === "box" || item.kind === "circle") && item.arrow === true)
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

                ctx.beginPath()
                ctx.arc(x1, y1, 3.2, 0, Math.PI * 2)
                ctx.fill()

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

    // Layer 3: Frosted Aurora Glass callout / caption / step / pinned pills
    // Geometry & connector endpoints are measured together in layout_annotation_labels().
    Repeater {
        model: root.marks || []
        delegate: Item {
            required property var modelData
            required property int index
            readonly property string labelText: modelData && modelData.text ? String(modelData.text).trim() : ""
            readonly property var lr: modelData && modelData.labelRect && modelData.labelRect.length === 4 ? modelData.labelRect : null
            readonly property var tokens: root.colorTokens(modelData ? modelData.color : "aurora")
            readonly property bool isPinned: !!(modelData && modelData.pin)
            readonly property int stepNum: modelData ? Number(modelData.stepNumber || 0) : 0
            readonly property bool isStep: !!(modelData && modelData.kind === "step" && stepNum > 0)
            readonly property bool hasMetaRow: isPinned || isStep
            readonly property real pillW: lr ? lr[2] : 0
            readonly property real pillH: lr ? lr[3] : 0
            Accessible.role: Accessible.StaticText
            Accessible.name: labelText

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

            Rectangle {
                anchors.fill: parent
                anchors.topMargin: 3
                anchors.bottomMargin: -3
                anchors.leftMargin: 1
                anchors.rightMargin: -1
                radius: 13
                color: "#2C0E1E44"
            }

            Rectangle {
                anchors.fill: parent
                anchors.margins: -2
                radius: 14
                color: "transparent"
                border.width: 2
                border.color: "#F2FFFFFF"
            }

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

                Row {
                    visible: hasMetaRow
                    x: 17
                    y: 6
                    spacing: 6

                    Rectangle {
                        visible: isStep
                        height: 16
                        width: stepChipText.implicitWidth + 10
                        radius: 8
                        color: tokens.chipBg
                        Text {
                            id: stepChipText
                            anchors.centerIn: parent
                            text: "STEP " + stepNum
                            font.family: Theme.fontFamily
                            font.pixelSize: 10
                            font.bold: true
                            font.letterSpacing: 0.5
                            color: tokens.stroke
                        }
                    }

                    Rectangle {
                        objectName: "annotationPinnedBadge-" + index
                        visible: isPinned
                        height: 16
                        width: pinChipRow.implicitWidth + 10
                        radius: 8
                        color: "#FCE8BD"
                        Row {
                            id: pinChipRow
                            anchors.centerIn: parent
                            spacing: 4
                            Rectangle {
                                width: 5
                                height: 5
                                radius: 2.5
                                anchors.verticalCenter: parent.verticalCenter
                                color: "#B45309"
                            }
                            Text {
                                text: "PINNED"
                                font.family: Theme.fontFamily
                                font.pixelSize: 9
                                font.bold: true
                                font.letterSpacing: 0.5
                                color: "#8A4F04"
                            }
                        }
                    }
                }

                Text {
                    id: pillLabel
                    x: 17
                    y: hasMetaRow ? 25 : Math.max(7, Math.floor((pillH - implicitHeight) * 0.5))
                    width: Math.max(20, pillW - 29)
                    text: labelText
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                    maximumLineCount: 6
                    elide: Text.ElideRight
                    font.family: Theme.fontFamily
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                    color: tokens.text
                }
            }
        }
    }

    // Layer 4: High-contrast circular numbered step badges (1..9) on target corners
    Repeater {
        model: root.marks || []
        delegate: Item {
            required property var modelData
            required property int index
            readonly property int stepNum: modelData ? Number(modelData.stepNumber || 0) : 0
            readonly property bool activeStep: !!(modelData && modelData.kind === "step" && stepNum > 0)
            readonly property var tokens: root.colorTokens(modelData ? modelData.color : "aurora")
            readonly property var boxRect: modelData && modelData.rect && modelData.rect.length === 4 ? modelData.rect
                                           : (modelData && modelData.targetRect && modelData.targetRect.length === 4 ? modelData.targetRect : null)
            readonly property var lr: modelData && modelData.labelRect && modelData.labelRect.length === 4 ? modelData.labelRect : null
            readonly property var endPt: modelData && modelData.end && modelData.end.length === 2 ? modelData.end : null
            readonly property real rawX: boxRect ? (boxRect[0] - 12) : lr ? (lr[0] - 11) : endPt ? (endPt[0] - 14) : 12
            readonly property real rawY: boxRect ? (boxRect[1] - 12) : lr ? (lr[1] - 11) : endPt ? (endPt[1] - 14) : 12

            objectName: "annotationStepBadge-" + index
            visible: activeStep
            x: Math.max(6, Math.min(rawX, Math.max(6, root.width - 34)))
            y: Math.max(6, Math.min(rawY, Math.max(6, root.height - 34)))
            width: 28
            height: 28
            opacity: root.reducedMotion ? 1.0 : 0.0

            Component.onCompleted: if (!root.reducedMotion) badgeFade.start()
            NumberAnimation on opacity {
                id: badgeFade
                from: 0.0
                to: 1.0
                duration: 180
                easing.type: Easing.OutCubic
                running: false
            }

            Rectangle {
                anchors.fill: parent
                anchors.margins: -2
                radius: 16
                color: "#F2FFFFFF"
            }

            Rectangle {
                anchors.fill: parent
                radius: 14
                gradient: Gradient {
                    GradientStop { position: 0.0; color: tokens.stroke }
                    GradientStop { position: 1.0; color: tokens.accentEnd }
                }
                border.width: 1.5
                border.color: "#E8FFFFFF"

                Text {
                    anchors.centerIn: parent
                    text: String(stepNum)
                    font.family: Theme.fontFamily
                    font.pixelSize: 13
                    font.bold: true
                    color: "white"
                }
            }
        }
    }
}
