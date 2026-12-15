import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Window

Flickable {
    id: scroll
    objectName: "settingsScroller"
    default property alias content: body.data
    contentWidth: width
    contentHeight: body.implicitHeight + 8
    boundsBehavior: Flickable.StopAtBounds
    flickableDirection: Flickable.VerticalFlick
    clip: true
    function revealFocusedControl() {
        const owner = scroll.Window.window
        const focused = owner ? owner.activeFocusItem : null
        if (!focused) return
        let ancestor = focused
        while (ancestor && ancestor !== body) ancestor = ancestor.parent
        if (!ancestor) return
        const point = focused.mapToItem(scroll.contentItem, 0, 0)
        const top = point.y - 12
        const bottom = point.y + focused.height + 12
        if (top < scroll.contentY) scroll.contentY = Math.max(0, top)
        else if (bottom > scroll.contentY + scroll.height)
            scroll.contentY = Math.max(0, Math.min(bottom - scroll.height, scroll.contentHeight - scroll.height))
    }
    Connections {
        target: scroll.Window.window
        function onActiveFocusItemChanged() { scroll.revealFocusedControl() }
    }
    ScrollBar.vertical: ScrollBar {
        policy: ScrollBar.AsNeeded
        active: true
        padding: 3
        contentItem: Rectangle { implicitWidth: 4; radius: 2; color: "#9AAED6" }
    }
    ColumnLayout {
        id: body
        width: scroll.width - 12
        spacing: 16
    }
}
