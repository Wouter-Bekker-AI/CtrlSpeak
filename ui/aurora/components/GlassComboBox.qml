import QtQuick
import QtQuick.Controls
ComboBox {
    id: control
    implicitHeight: 40
    leftPadding: 12
    rightPadding: 30
    font.family: Theme.fontFamily
    font.pixelSize: 12
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    contentItem: Text {
        text: control.displayText
        font: control.font
        color: control.enabled ? Theme.text : Theme.muted
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }
    indicator: Text {
        x: control.width - width - 12
        anchors.verticalCenter: parent.verticalCenter
        text: "⌄"
        color: Theme.text
        font.pixelSize: 17
    }
    background: Rectangle {
        radius: 10
        color: control.enabled ? "#FBFCFF" : Theme.cardAlt
        border.color: control.activeFocus ? Theme.accent : Theme.outline
        border.width: control.activeFocus ? 2 : 1
    }
    delegate: ItemDelegate {
        width: control.width
        text: control.textAt(index)
        font: control.font
        highlighted: control.highlightedIndex === index
        contentItem: Text { text: parent.text; font: control.font; color: Theme.text; elide: Text.ElideRight; verticalAlignment: Text.AlignVCenter }
        background: Rectangle { color: parent.highlighted ? "#DFE9FF" : "#FBFCFF"; radius: 7 }
    }
    popup: Popup {
        y: control.height + 5
        width: control.width
        implicitHeight: Math.min(contentItem.implicitHeight + 12, 300)
        padding: 6
        contentItem: ListView {
            clip: true
            implicitHeight: contentHeight
            model: control.popup.visible ? control.delegateModel : null
            currentIndex: control.highlightedIndex
            ScrollIndicator.vertical: ScrollIndicator {}
        }
        background: Rectangle { color: "#FBFCFF"; radius: 12; border.color: Theme.outline }
    }
}
