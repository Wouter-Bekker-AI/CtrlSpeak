import QtQuick
import QtQuick.Controls
import QtQuick.Window
Item {
    id: hero
    property string title: "Ready to dictate"
    property string detail: "System microphone"
    property string phase: "idle"
    property real level: 0
    property string levelLabel: "Mic level " + Math.round(level) + " / 100"
    property bool reducedMotion: false
    readonly property bool muted: phase === "muted" || phase === "paused" || phase === "editing"
    readonly property bool animate: visible && Window.window !== null && Window.window.visible && !reducedMotion && !muted
    implicitHeight: 320
    clip: true
    Rectangle {
        anchors.fill: parent
        radius: 26
        border.color: "#DFFFFFFF"
        border.width: 1
        gradient: Gradient {
            GradientStop { position: 0; color: "#EDEEFF" }
            GradientStop { position: .50; color: "#F7FAFF" }
            GradientStop { position: 1; color: "#EAF1FF" }
        }
    }
    Image {
        id: ribbon
        anchors.centerIn: parent
        width: parent.width * 1.02
        height: parent.height * .98
        source: "../../../assets/aurora/ribbon-loop.png"
        fillMode: Image.Stretch
        smooth: true
        opacity: hero.muted ? .48 : .85
        transform: Rotation { id: ribbonRotation; origin.x: ribbon.width / 2; origin.y: ribbon.height / 2; angle: -2 }
        SequentialAnimation {
            running: hero.animate
            loops: Animation.Infinite
            NumberAnimation { target: ribbonRotation; property: "angle"; from: -2; to: 2; duration: 6200; easing.type: Easing.InOutSine }
            NumberAnimation { target: ribbonRotation; property: "angle"; from: 2; to: -2; duration: 6200; easing.type: Easing.InOutSine }
        }
        SequentialAnimation on scale {
            running: hero.animate
            loops: Animation.Infinite
            NumberAnimation { from: .96; to: 1.025; duration: 5200; easing.type: Easing.InOutSine }
            NumberAnimation { from: 1.025; to: .96; duration: 5200; easing.type: Easing.InOutSine }
        }
    }
    Image {
        width: Math.min(90, parent.width * .15)
        height: width
        anchors.horizontalCenter: parent.horizontalCenter
        y: parent.height * .16
        source: "../../../assets/aurora/microphone-tile.png"
        smooth: true
        opacity: hero.muted ? .65 : 1
        Accessible.ignored: true
    }
    Text {
        anchors.horizontalCenter: parent.horizontalCenter
        y: parent.height * .50
        width: parent.width - 42
        text: hero.title
        color: hero.muted ? Theme.warning : Theme.text
        horizontalAlignment: Text.AlignHCenter
        wrapMode: Text.WordWrap
        font.family: Theme.fontFamily
        font.pixelSize: Math.min(29, Math.max(20, parent.width * .043))
        font.weight: Font.Bold
        Accessible.role: Accessible.StaticText
        Accessible.name: text
    }
    Text {
        anchors.horizontalCenter: parent.horizontalCenter
        y: parent.height * .68
        width: parent.width - 46
        text: hero.detail
        color: Theme.muted
        horizontalAlignment: Text.AlignHCenter
        wrapMode: Text.WordWrap
        maximumLineCount: 2
        elide: Text.ElideRight
        font.family: Theme.fontFamily
        font.pixelSize: 13
    }
    Text {
        anchors.horizontalCenter: parent.horizontalCenter
        y: parent.height * .83
        text: hero.muted ? "Microphone muted" : hero.levelLabel
        color: hero.muted ? Theme.warning : Theme.muted
        font.family: Theme.fontFamily
        font.pixelSize: 12
    }
}
