import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "../components"

ProgressBar {
    id: progress
    Layout.fillWidth: true
    from: 0
    to: 100
    implicitHeight: 9
    background: Rectangle { color: "#DDE5F6"; radius: 5 }
    contentItem: Item {
        Rectangle {
            width: progress.visualPosition * parent.width
            height: parent.height
            radius: 5
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0; color: "#4A8DFF" }
                GradientStop { position: 1; color: "#3659E9" }
            }
        }
    }
}
