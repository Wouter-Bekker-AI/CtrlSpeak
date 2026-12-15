import QtQuick
import QtQuick.Layouts
import "../components"

GlassCard {
    id: card
    default property alias content: body.data
    property real padding: 22
    implicitHeight: body.implicitHeight + padding * 2
    Layout.fillWidth: true
    ColumnLayout {
        id: body
        anchors { top: parent.top; left: parent.left; right: parent.right; margins: card.padding }
        spacing: 12
    }
}
